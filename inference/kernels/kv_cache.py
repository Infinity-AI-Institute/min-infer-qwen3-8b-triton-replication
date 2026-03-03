"""KV Cache management for autoregressive decoding."""
from __future__ import annotations

import torch


class KVCache:
    """Pre-allocated key-value cache for all layers.

    Stores K and V tensors for each layer, supporting incremental updates
    during autoregressive generation.

    Layout per layer: K and V each have shape [B, num_kv_heads, max_seq_len, head_dim].
    """

    def __init__(
        self,
        num_layers: int,
        batch_size: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        assert num_layers > 0, f"num_layers must be > 0, got {num_layers}"
        assert max_seq_len > 0, f"max_seq_len must be > 0, got {max_seq_len}"

        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.current_len = 0

        # Pre-allocate: [num_layers, 2, B, num_kv_heads, max_seq_len, head_dim]
        self.cache = torch.zeros(
            num_layers, 2, batch_size, num_kv_heads, max_seq_len, head_dim,
            dtype=dtype, device=device,
        )

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Insert new K,V values at given positions and return the full cached K,V.

        Args:
            layer_idx: Which layer's cache to update.
            k: New key tensor [B, num_kv_heads, S_new, head_dim].
            v: New value tensor [B, num_kv_heads, S_new, head_dim].
            positions: Position indices [B, S_new].

        Returns:
            Tuple of (cached_k, cached_v) each [B, num_kv_heads, current_len, head_dim].
        """
        assert 0 <= layer_idx < self.num_layers, f"layer_idx {layer_idx} out of range [0, {self.num_layers})"
        assert k.shape == v.shape, f"k and v shapes must match: {k.shape} vs {v.shape}"

        B, H, S_new, D = k.shape
        assert H == self.num_kv_heads, f"Expected {self.num_kv_heads} kv heads, got {H}"
        assert D == self.head_dim, f"Expected head_dim {self.head_dim}, got {D}"

        # Scatter new values into cache at the specified positions
        for b in range(B):
            pos = positions[b]  # [S_new]
            self.cache[layer_idx, 0, b, :, pos, :] = k[b]
            self.cache[layer_idx, 1, b, :, pos, :] = v[b]

        # Update current length
        max_pos = int(positions.max().item()) + 1
        self.current_len = max(self.current_len, max_pos)

        # Return cached K, V up to current length
        cached_k = self.cache[layer_idx, 0, :, :, :self.current_len, :]
        cached_v = self.cache[layer_idx, 1, :, :, :self.current_len, :]
        return cached_k, cached_v

    def reset(self) -> None:
        """Reset the cache for a new generation sequence."""
        self.cache.zero_()
        self.current_len = 0


class KVCacheBatched:
    """Pre-allocated key-value cache for continuous batching with per-slot sequence lengths.

    Layout: [num_layers, 2, max_slots, num_kv_heads, max_seq_len, head_dim]
    Dimension 1: 0 = K, 1 = V
    """

    def __init__(
        self,
        num_layers: int,
        max_slots: int,
        num_kv_heads: int,
        max_seq_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: str,
    ) -> None:
        self.num_layers = num_layers
        self.max_slots = max_slots
        self.num_kv_heads = num_kv_heads
        self.max_seq_len = max_seq_len
        self.head_dim = head_dim
        self.device = device

        # CPU-side per-slot sequence length tracker
        self.seq_lens: list[int] = [0] * max_slots

        # Pre-allocate cache
        self.cache = torch.zeros(
            num_layers, 2, max_slots, num_kv_heads, max_seq_len, head_dim,
            dtype=dtype, device=device,
        )

    def write_kv_decode(
        self,
        layer_idx: int,
        slot_indices: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        write_positions: torch.Tensor,
    ) -> None:
        """Scatter one decode step's K/V into the per-slot cache.

        Does NOT update seq_lens — caller must call advance_seq_lens() after all layers.

        Args:
            layer_idx: Which layer's cache to update.
            slot_indices: [B_active] int64 — which slots to write into.
            k: [B_active, num_kv_heads, 1, head_dim] new key values.
            v: [B_active, num_kv_heads, 1, head_dim] new value values.
            write_positions: [B_active] int64 — position index to write in each slot.
        """
        slots = slot_indices.tolist()
        positions = write_positions.tolist()
        for i, (s, pos) in enumerate(zip(slots, positions)):
            self.cache[layer_idx, 0, s, :, pos, :] = k[i, :, 0, :]
            self.cache[layer_idx, 1, s, :, pos, :] = v[i, :, 0, :]

    def advance_seq_lens(self, slot_indices: torch.Tensor) -> None:
        """Increment seq_lens by 1 for each active slot. Call once per decode step."""
        for s in slot_indices.tolist():
            self.seq_lens[s] += 1

    def get_write_positions(self, slot_indices: torch.Tensor) -> torch.Tensor:
        """Return [B_active] int64 write positions (= current seq_len before this step)."""
        slots = slot_indices.tolist()
        lens = [self.seq_lens[s] for s in slots]
        return torch.tensor(lens, dtype=torch.int64, device=self.device)

    def get_seq_lens_tensor(self, slot_indices: torch.Tensor) -> torch.Tensor:
        """Return [B_active] int32 CUDA tensor of current seq_lens for given slots."""
        slots = slot_indices.tolist()
        lens = [self.seq_lens[s] for s in slots]
        return torch.tensor(lens, dtype=torch.int32, device=self.device)

    def reset_slot(self, slot: int) -> None:
        """Zero out cache and reset seq_len for one slot."""
        self.cache[:, :, slot, :, :, :].zero_()
        self.seq_lens[slot] = 0


class SlotKVCache:
    """Adapter that routes KVCache-style update() calls into a specific slot of KVCacheBatched.

    This lets the existing QwenModel.forward() (which calls kv_cache.update() at each layer)
    write prefill K/V directly into slot `slot` of the shared batched cache — no copy needed.
    """

    def __init__(self, batched: KVCacheBatched, slot: int) -> None:
        self.batched = batched
        self.slot = slot
        self.current_len: int = 0

    def update(
        self,
        layer_idx: int,
        k: torch.Tensor,
        v: torch.Tensor,
        positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write prefill K/V into slot and return views of the cached K/V.

        Args:
            layer_idx: Layer index.
            k: [1, num_kv_heads, S_new, head_dim]
            v: [1, num_kv_heads, S_new, head_dim]
            positions: [1, S_new] position indices

        Returns:
            (cached_k, cached_v) each [1, num_kv_heads, current_len, head_dim]
        """
        # k[0]: [H_kv, S_new, D]; pos: [S_new] — advanced index into max_seq_len dim
        pos = positions[0]  # [S_new]
        self.batched.cache[layer_idx, 0, self.slot, :, pos, :] = k[0]
        self.batched.cache[layer_idx, 1, self.slot, :, pos, :] = v[0]

        max_pos = int(positions.max().item()) + 1
        self.current_len = max(self.current_len, max_pos)
        self.batched.seq_lens[self.slot] = self.current_len

        cached_k = self.batched.cache[layer_idx, 0, self.slot, :, :self.current_len, :].unsqueeze(0)
        cached_v = self.batched.cache[layer_idx, 1, self.slot, :, :self.current_len, :].unsqueeze(0)
        return cached_k, cached_v

    def reset(self) -> None:
        self.batched.reset_slot(self.slot)
        self.current_len = 0
