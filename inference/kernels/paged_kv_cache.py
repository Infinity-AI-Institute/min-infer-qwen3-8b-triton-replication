"""Paged KV cache for continuous batching with flash attention.

Memory layout:
    key_cache: [num_layers, total_blocks, H_kv, block_size, head_dim]
    val_cache: [num_layers, total_blocks, H_kv, block_size, head_dim]

Each physical block holds `block_size` (default 16) token positions for all KV heads.
Sequences are assigned a list of physical block IDs (their block table).
Block tables are managed CPU-side; GPU copies are built on-demand for kernel calls.
"""
from __future__ import annotations

import math
from typing import Optional

import torch


class BlockAllocator:
    """Simple free-list allocator for physical KV cache blocks.

    Keeps the free list sorted so that each batch of allocations receives
    consecutive block IDs.  Consecutive blocks for a sequence occupy
    consecutive addresses in the KV cache tensor → sequential DRAM access
    during FA3 paged decode attention → improved HBM burst efficiency.

    Sorting is lazy: done once per allocate() call after one or more free()
    calls have dirtied the list.  For the canonical benchmark (all 88 seqs
    completing together per wave), only 7 sorts happen (one per wave start),
    each taking <1 ms for ~7174 blocks.
    """

    def __init__(self, total_blocks: int) -> None:
        self.total_blocks = total_blocks
        self._free: list[int] = list(range(total_blocks))
        self._sorted: bool = True  # free list is sorted ascending at init

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_used(self) -> int:
        return self.total_blocks - len(self._free)

    def allocate(self, n: int) -> list[int]:
        """Pop n block IDs from the free list. Raises if not enough free blocks.

        Always returns the highest available block IDs (from the sorted tail)
        so that consecutive allocate() calls within one wave produce contiguous
        block-ID ranges per sequence.
        """
        if len(self._free) < n:
            raise RuntimeError(
                f"Out of KV cache blocks: need {n}, have {len(self._free)}"
            )
        if not self._sorted:
            self._free.sort()
            self._sorted = True
        blocks = self._free[-n:]
        self._free = self._free[:-n]
        return blocks

    def free(self, block_ids: list[int]) -> None:
        """Return block IDs to the free list."""
        self._free.extend(block_ids)
        self._sorted = False  # list may be unsorted after extend


class PagedKVCache:
    """Pre-allocated paged KV cache for all layers.

    Block layout per layer (NHD — FlashAttention-3 native format):
        key_cache[layer, block_id, slot_in_block, h_kv, dim]
        val_cache[layer, block_id, slot_in_block, h_kv, dim]

    NHD layout enables FA3 paged fp8 prefill (3.35× vs FlashInfer fp8 HND),
    FlashInfer decode with kv_layout="NHD", and cheap gather without permute.
    """

    def __init__(
        self,
        num_layers: int,
        total_blocks: int,
        num_kv_heads: int,
        block_size: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        self.num_layers = num_layers
        self.total_blocks = total_blocks
        self.num_kv_heads = num_kv_heads
        self.block_size = block_size
        self.head_dim = head_dim
        self.device = device

        # Physical block storage
        self.key_cache = torch.zeros(
            num_layers, total_blocks, block_size, num_kv_heads, head_dim,
            dtype=dtype, device=device,
        )
        self.val_cache = torch.zeros(
            num_layers, total_blocks, block_size, num_kv_heads, head_dim,
            dtype=dtype, device=device,
        )

        # CPU-side block tables and sequence lengths
        self._block_tables: dict[int, list[int]] = {}   # seq_id → [physical_block_ids]
        self._seq_lens: dict[int, int] = {}             # seq_id → valid token count

        self._allocator = BlockAllocator(total_blocks)

    # ── block / sequence management ──────────────────────────────────────────

    def allocate_seq(self, seq_id: int, n_tokens: int) -> None:
        """Allocate enough blocks for n_tokens and register the sequence."""
        assert seq_id not in self._block_tables, f"seq_id {seq_id} already allocated"
        n_blocks = math.ceil(n_tokens / self.block_size)
        blocks = self._allocator.allocate(n_blocks)
        self._block_tables[seq_id] = blocks
        self._seq_lens[seq_id] = 0

    def append_tokens(self, seq_id: int, n_new: int) -> None:
        """Allocate additional blocks if n_new tokens overflow the last block."""
        current = self._seq_lens[seq_id]
        needed_slots = current + n_new
        needed_blocks = math.ceil(needed_slots / self.block_size)
        current_blocks = len(self._block_tables[seq_id])
        if needed_blocks > current_blocks:
            extra = self._allocator.allocate(needed_blocks - current_blocks)
            self._block_tables[seq_id].extend(extra)

    def free_seq(self, seq_id: int) -> None:
        """Return all blocks for seq_id to the free list."""
        blocks = self._block_tables.pop(seq_id, [])
        self._seq_lens.pop(seq_id, None)
        self._allocator.free(blocks)

    def advance_seq_lens(self, seq_ids: list[int], n_new: int = 1) -> None:
        """Increment seq_lens[seq_id] += n_new for each sequence."""
        for seq_id in seq_ids:
            self._seq_lens[seq_id] += n_new

    def get_seq_len(self, seq_id: int) -> int:
        return self._seq_lens[seq_id]

    # ── GPU tensor builders ───────────────────────────────────────────────────

    def get_block_tables_tensor(
        self,
        seq_ids: list[int],
        max_blocks: Optional[int] = None,
    ) -> torch.Tensor:
        """Build [len(seq_ids), max_blocks] int32 CUDA tensor, padded with -1."""
        if max_blocks is None:
            max_blocks = max((len(self._block_tables[s]) for s in seq_ids), default=1)
        table = torch.full(
            (len(seq_ids), max_blocks), -1, dtype=torch.int32, device=self.device
        )
        for i, seq_id in enumerate(seq_ids):
            blocks = self._block_tables[seq_id]
            n = min(len(blocks), max_blocks)
            table[i, :n] = torch.tensor(blocks[:n], dtype=torch.int32)
        return table

    def get_context_lens_tensor(self, seq_ids: list[int]) -> torch.Tensor:
        """Return [len(seq_ids)] int32 CUDA tensor of current seq_lens."""
        lens = [self._seq_lens[s] for s in seq_ids]
        return torch.tensor(lens, dtype=torch.int32, device=self.device)

    @property
    def num_free_blocks(self) -> int:
        return self._allocator.num_free

    @property
    def num_used_blocks(self) -> int:
        return self._allocator.num_used


def gather_kv_from_blocks(
    cache: torch.Tensor,
    block_table: list[int],
    seq_len: int,
    block_size: int,
) -> torch.Tensor:
    """Gather cached KV tokens for one sequence into a dense tensor.

    Used during chunked prefill: fetch the prior-context K or V (already
    written by earlier chunks) so it can be concatenated with the current
    chunk's K/V before calling attention().

    Args:
        cache: [total_blocks, block_size, H_kv, head_dim]  (one layer's K or V, NHD layout)
        block_table: list of physical block IDs for this sequence (CPU list)
        seq_len: number of valid tokens to gather (== ctx_len for this seq)
        block_size: tokens per physical block

    Returns:
        [seq_len, H_kv, head_dim]
    """
    if seq_len == 0:
        H_kv, head_dim = cache.shape[2], cache.shape[3]
        return torch.empty(0, H_kv, head_dim, dtype=cache.dtype, device=cache.device)

    n_blocks = (seq_len + block_size - 1) // block_size
    block_ids = torch.tensor(
        block_table[:n_blocks], dtype=torch.int64, device=cache.device
    )

    # cache[block_ids]: [n_blocks, block_size, H_kv, head_dim]  (NHD — no permute needed)
    gathered = cache[block_ids].reshape(n_blocks * block_size, cache.shape[2], cache.shape[3])
    return gathered[:seq_len].contiguous()
