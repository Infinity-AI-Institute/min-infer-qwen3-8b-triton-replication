"""Public inference runtime API: RuntimeConfig and InferenceRuntime."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from inference.dtype_utils import resolve_dtype
from inference.model_loader import load_model_config, load_tokenizer, load_weights
from inference.models.registry import get_model_class
from inference.sampling import sample_token


@dataclass
class RuntimeConfig:
    """Configuration for the inference runtime."""

    model_id: str
    device: str = "cuda"
    dtype: str = "auto"
    backend: str = "triton"
    max_seq_len: int = 4096
    seed: int = 42


class InferenceRuntime:
    """Minimal decoder-only text generation runtime.

    Usage:
        config = RuntimeConfig(model_id="Qwen/Qwen3-4B")
        runtime = InferenceRuntime(config)
        runtime.load()
        text = runtime.generate("Hello world", max_new_tokens=32)
    """

    def __init__(self, config: RuntimeConfig) -> None:
        self.config = config
        self.tokenizer = None
        self.model = None
        self.model_config: dict = {}
        self.resolved_dtype: torch.dtype = torch.float32
        self._loaded = False

    def load(self) -> None:
        """Load tokenizer, model config, weights, and build the model."""
        self.model_config = load_model_config(self.config.model_id)
        self.resolved_dtype = resolve_dtype(
            requested=self.config.dtype,
            model_config=self.model_config,
            device=self.config.device,
        )
        self.tokenizer = load_tokenizer(self.config.model_id)

        model_cls = get_model_class(self.model_config)
        self.model = model_cls(
            config=self.model_config,
            dtype=self.resolved_dtype,
            device=self.config.device,
            max_seq_len=self.config.max_seq_len,
        )

        weights = load_weights(self.config.model_id, dtype=self.resolved_dtype, device=self.config.device)
        self.model.load_weights(weights)
        self._loaded = True

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        top_k: int = 1,
        top_p: float = 1.0,
        seed: int | None = None,
        min_new_tokens: int = 0,
        ignore_eos: bool = False,
        eos_token_id: int | None = None,
        stop: str | None = None,
        stop_token_ids: list[int] | None = None,
        do_sample: bool = False,
    ) -> str:
        """Generate text autoregressively from a prompt string.

        Args:
            prompt: Input text to continue from.
            max_new_tokens: Maximum number of tokens to generate.
            temperature: Sampling temperature. 0.0 means greedy.
            top_k: Top-k filtering. 1 means greedy.
            top_p: Nucleus sampling threshold.
            seed: RNG seed for reproducibility. Falls back to config.seed.
            min_new_tokens: Minimum tokens to generate before allowing EOS.
            ignore_eos: If True, never stop on EOS.
            eos_token_id: Override EOS token ID.
            stop: Stop string (generation stops if this appears in output).
            stop_token_ids: Additional token IDs that trigger stop.
            do_sample: If True, use sampling even with temperature > 0.

        Returns:
            Generated text string (prompt + continuation).
        """
        assert self._loaded, "Call .load() before .generate()"
        assert self.tokenizer is not None
        assert self.model is not None

        effective_seed = seed if seed is not None else self.config.seed
        torch.manual_seed(effective_seed)
        if self.config.device == "cuda":
            torch.cuda.manual_seed(effective_seed)

        # Determine EOS token
        if eos_token_id is None:
            eos_token_id = self.tokenizer.eos_token_id
        stop_ids = set(stop_token_ids or [])
        if eos_token_id is not None and not ignore_eos:
            stop_ids.add(eos_token_id)

        # Tokenize prompt
        input_ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.config.device)
        assert input_ids.ndim == 2, f"Expected 2D input_ids, got shape {input_ids.shape}"
        prompt_len = input_ids.shape[1]

        # Reset KV cache
        self.model.reset_cache()

        # Prefill: process entire prompt
        positions = torch.arange(prompt_len, device=self.config.device).unsqueeze(0)
        logits = self.model.forward(input_ids, positions, is_prefill=True)
        # logits shape: [B, S, vocab_size] — take last position
        next_logits = logits[:, -1, :]

        generated_ids: list[int] = []

        for step in range(max_new_tokens):
            use_sampling = do_sample or (temperature > 0.0 and top_k != 1)
            token_id = sample_token(
                next_logits,
                temperature=temperature if use_sampling else 0.0,
                top_k=top_k,
                top_p=top_p,
            )

            generated_ids.append(token_id)

            # Check stop conditions
            if step >= min_new_tokens:
                if token_id in stop_ids:
                    break
                if stop is not None:
                    decoded_so_far = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                    if stop in decoded_so_far:
                        break

            # Decode step: single token
            token_tensor = torch.tensor([[token_id]], device=self.config.device, dtype=torch.long)
            pos = torch.tensor([[prompt_len + step]], device=self.config.device, dtype=torch.long)
            logits = self.model.forward(token_tensor, pos, is_prefill=False)
            next_logits = logits[:, -1, :]

        all_ids = input_ids[0].tolist() + generated_ids
        return self.tokenizer.decode(all_ids, skip_special_tokens=True)
