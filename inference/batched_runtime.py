"""Continuous-batching (Orca-style) inference runtime for Qwen3.

Iteration-level scheduling: all active decode slots share one forward pass per step.
GEMMs are B_active× larger than single-stream → GPU becomes compute-bound.

Usage:
    from inference.batched_runtime import BatchedRuntime, BatchedRuntimeConfig
    rt = BatchedRuntime(BatchedRuntimeConfig(model_id="Qwen/Qwen3-8B", max_batch_size=32))
    rt.load()
    text = rt.generate("Hello, world!", max_new_tokens=128)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from inference.dtype_utils import resolve_dtype
from inference.kernels.kv_cache import KVCacheBatched, SlotKVCache
from inference.model_loader import load_model_config, load_tokenizer, load_weights
from inference.models.qwen import QwenModel
from inference.models.registry import get_model_class
from inference.sampling import sample_batch
from inference.scheduler import RequestSlot, Scheduler, SlotState


@dataclass
class BatchedRuntimeConfig:
    """Configuration for the continuous-batching runtime."""

    model_id: str
    device: str = "cuda"
    dtype: str = "auto"
    max_seq_len: int = 4096
    max_batch_size: int = 32
    seed: int = 42


class BatchedRuntime:
    """Continuous-batching inference runtime.

    Supports submit() + step() for fine-grained control, or generate() for convenience.
    """

    def __init__(self, config: BatchedRuntimeConfig) -> None:
        self.config = config
        self.tokenizer = None
        self.model: Optional[QwenModel] = None
        self.scheduler: Optional[Scheduler] = None
        self._loaded = False
        self._pending_results: dict[int, list[int]] = {}  # request_id → generated_ids

    def load(self) -> None:
        """Load model weights and initialise KV cache."""
        model_config = load_model_config(self.config.model_id)
        resolved_dtype = resolve_dtype(
            requested=self.config.dtype,
            model_config=model_config,
            device=self.config.device,
        )
        self.tokenizer = load_tokenizer(self.config.model_id)

        model_cls = get_model_class(model_config)
        self.model = model_cls(
            config=model_config,
            dtype=resolved_dtype,
            device=self.config.device,
            max_seq_len=self.config.max_seq_len,
        )

        weights = load_weights(
            self.config.model_id, dtype=resolved_dtype, device=self.config.device
        )
        self.model.load_weights(weights)
        self.model.reset_cache_batched(self.config.max_batch_size)

        self.scheduler = Scheduler(max_slots=self.config.max_batch_size)
        self._loaded = True

    # ── public API ──────────────────────────────────────────────────────────

    def submit(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        eos_token_id: Optional[int] = None,
    ) -> Optional[int]:
        """Tokenise and enqueue a prompt. Returns request_id (None if queue full)."""
        assert self._loaded, "Call load() first"
        if eos_token_id is None and self.tokenizer is not None:
            eos_token_id = self.tokenizer.eos_token_id

        prompt_ids = self.tokenizer.encode(prompt)
        req_id = self.scheduler.add_request(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
        )
        return req_id

    def step(self) -> list[tuple[int, str]]:
        """Run one iteration: prefill any new requests, then one decode step.

        Returns a list of (request_id, generated_text) for any requests that
        finished during this step.
        """
        assert self._loaded

        completed: list[tuple[int, str]] = []

        # ── Phase 1: prefill new requests one at a time ──────────────────────
        for slot in self.scheduler.get_prefilling_slots():
            self._prefill_slot(slot)
            self.scheduler.mark_decoding(slot.slot_idx)

        # ── Phase 2: batched decode step ─────────────────────────────────────
        decode_slots = self.scheduler.get_decoding_slots()
        if decode_slots:
            next_tokens = self._decode_step(decode_slots)  # [B_active] int64

            for i, slot in enumerate(decode_slots):
                token_id = int(next_tokens[i].item())
                slot.generated_ids.append(token_id)
                slot.last_token = token_id
                slot.current_pos += 1

                done = False
                if slot.eos_token_id is not None and token_id == slot.eos_token_id:
                    done = True
                elif len(slot.generated_ids) >= slot.max_new_tokens:
                    done = True

                if done:
                    self.scheduler.mark_done(slot.slot_idx)
                    text = self._decode_ids(slot.prompt_ids + slot.generated_ids)
                    completed.append((slot.request_id, text))
                    # Reset KV cache slot and return to free list
                    self.model.kv_cache_batched.reset_slot(slot.slot_idx)
                    self.scheduler.free_slot(slot.slot_idx)

        return completed

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Convenience: submit one request, step until done, return text."""
        assert self._loaded
        req_id = self.submit(prompt, max_new_tokens=max_new_tokens)
        assert req_id is not None, "No free slots"

        while True:
            results = self.step()
            for rid, text in results:
                if rid == req_id:
                    return text

    # ── internals ────────────────────────────────────────────────────────────

    def _prefill_slot(self, slot: RequestSlot) -> None:
        """Run prefill for one slot using the SlotKVCache adapter."""
        prompt_ids = slot.prompt_ids
        L = len(prompt_ids)
        device = self.config.device

        # Reset the slot's cache region
        self.model.kv_cache_batched.reset_slot(slot.slot_idx)

        # Use a SlotKVCache adapter so QwenModel.forward() writes into this slot
        slot_kv = SlotKVCache(self.model.kv_cache_batched, slot.slot_idx)
        self.model.kv_cache = slot_kv

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        positions = torch.arange(L, device=device).unsqueeze(0)  # [1, L]

        logits = self.model.forward(input_ids, positions, is_prefill=True)

        # Sample the first decode token from the last prefill logit
        first_token = int(logits[0, -1, :].argmax().item())
        slot.generated_ids.append(first_token)
        slot.last_token = first_token

    def _decode_step(self, decode_slots: list[RequestSlot]) -> torch.Tensor:
        """Run one batched decode step for all active slots.

        Returns [B_active] int64 next token IDs.
        """
        device = self.config.device
        B = len(decode_slots)

        token_ids = torch.tensor(
            [[s.last_token] for s in decode_slots],
            dtype=torch.long, device=device,
        )  # [B, 1]

        positions = torch.tensor(
            [[s.current_pos] for s in decode_slots],
            dtype=torch.long, device=device,
        )  # [B, 1]

        slot_indices = torch.tensor(
            [s.slot_idx for s in decode_slots],
            dtype=torch.int64, device=device,
        )  # [B]

        logits = self.model.forward_decode_batched(token_ids, positions, slot_indices)
        # logits: [B, 1, vocab_size]

        return sample_batch(logits[:, 0, :], temperature=0.0)  # [B]

    def _decode_ids(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)
