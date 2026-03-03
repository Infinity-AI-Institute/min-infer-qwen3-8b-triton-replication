"""Qwen3 model adapter: decoder-only transformer stack.

Implements the full Qwen3ForCausalLM architecture with:
- GQA (Grouped Query Attention) with 32 Q heads, 8 KV heads
- Per-head Q/K RMSNorm (Qwen3-specific)
- RoPE positional embeddings
- SwiGLU MLP
- Tied word embeddings (lm_head = embed_tokens)
"""
from __future__ import annotations

import torch

from inference.kernels.attention import attention, attention_decode_batched
from inference.kernels.embedding import embedding
from inference.kernels.kv_cache import KVCache, KVCacheBatched
from inference.kernels.lm_head import lm_head
from inference.kernels.mlp_swiglu import swiglu_mlp, silu_mul
from inference.kernels.rmsnorm import rmsnorm
from inference.kernels.rope import apply_rope


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat KV heads to match Q head count for GQA.

    Args:
        x: [B, num_kv_heads, S, head_dim]
        n_rep: Number of times to repeat each KV head.

    Returns:
        [B, num_kv_heads * n_rep, S, head_dim]
    """
    if n_rep == 1:
        return x
    B, H, S, D = x.shape
    x = x[:, :, None, :, :].expand(B, H, n_rep, S, D)
    return x.reshape(B, H * n_rep, S, D)


class QwenTransformerBlock:
    """Single Qwen3 decoder layer."""

    def __init__(
        self,
        layer_idx: int,
        num_attention_heads: int,
        num_kv_heads: int,
        hidden_size: int,
        head_dim: int,
        intermediate_size: int,
        rms_norm_eps: float,
        rope_theta: float,
        has_qk_norm: bool,
    ) -> None:
        self.layer_idx = layer_idx
        self.num_attention_heads = num_attention_heads
        self.num_kv_heads = num_kv_heads
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        self.intermediate_size = intermediate_size
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.has_qk_norm = has_qk_norm
        self.kv_group_size = num_attention_heads // num_kv_heads

        # Weight placeholders — filled by load_weights
        self.input_layernorm_weight: torch.Tensor | None = None
        self.post_attn_layernorm_weight: torch.Tensor | None = None
        self.q_proj_weight: torch.Tensor | None = None
        self.k_proj_weight: torch.Tensor | None = None
        self.v_proj_weight: torch.Tensor | None = None
        self.o_proj_weight: torch.Tensor | None = None
        self.q_norm_weight: torch.Tensor | None = None
        self.k_norm_weight: torch.Tensor | None = None
        self.gate_proj_weight: torch.Tensor | None = None
        self.up_proj_weight: torch.Tensor | None = None
        self.down_proj_weight: torch.Tensor | None = None

        # FP8 scale inverses (None when bf16 checkpoint)
        self.q_proj_scale_inv:    torch.Tensor | None = None
        self.k_proj_scale_inv:    torch.Tensor | None = None
        self.v_proj_scale_inv:    torch.Tensor | None = None
        self.o_proj_scale_inv:    torch.Tensor | None = None
        self.gate_proj_scale_inv: torch.Tensor | None = None
        self.up_proj_scale_inv:   torch.Tensor | None = None
        self.down_proj_scale_inv: torch.Tensor | None = None
        self.is_fp8: bool = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCache,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Forward pass for one decoder layer.

        Args:
            hidden_states: [B, S, hidden_size]
            positions: [B, S] position indices
            kv_cache: KV cache instance
            is_prefill: Whether this is prefill (True) or decode (False)

        Returns:
            [B, S, hidden_size]
        """
        B, S, _ = hidden_states.shape
        residual = hidden_states

        # Pre-attention norm
        hidden_states = rmsnorm(hidden_states, self.input_layernorm_weight, self.rms_norm_eps)

        # Q, K, V projections
        q = torch.nn.functional.linear(hidden_states, self.q_proj_weight)  # [B, S, num_heads * head_dim]
        k = torch.nn.functional.linear(hidden_states, self.k_proj_weight)  # [B, S, num_kv_heads * head_dim]
        v = torch.nn.functional.linear(hidden_states, self.v_proj_weight)  # [B, S, num_kv_heads * head_dim]

        # Reshape to [B, H, S, D]
        q = q.view(B, S, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Qwen3 per-head Q/K RMSNorm
        if self.has_qk_norm and self.q_norm_weight is not None and self.k_norm_weight is not None:
            # Apply rmsnorm over the head_dim dimension for each head
            q_shape = q.shape  # [B, H, S, D]
            k_shape = k.shape
            q = rmsnorm(q.reshape(-1, self.head_dim), self.q_norm_weight, self.rms_norm_eps).reshape(q_shape)
            k = rmsnorm(k.reshape(-1, self.head_dim), self.k_norm_weight, self.rms_norm_eps).reshape(k_shape)

        # RoPE
        q, k = apply_rope(q, k, positions, theta=self.rope_theta)

        # KV cache update
        cached_k, cached_v = kv_cache.update(self.layer_idx, k, v, positions)

        # Expand KV heads for GQA
        cached_k = repeat_kv(cached_k, self.kv_group_size)
        cached_v = repeat_kv(cached_v, self.kv_group_size)

        # Attention
        attn_out = attention(q, cached_k, cached_v, is_causal=True)  # [B, H, S, D]

        # Reshape back to [B, S, hidden_size_attn]
        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, S, self.num_attention_heads * self.head_dim)

        # Output projection
        attn_out = torch.nn.functional.linear(attn_out, self.o_proj_weight)

        # Residual connection
        hidden_states = residual + attn_out

        # Post-attention norm + MLP
        residual = hidden_states
        hidden_states = rmsnorm(hidden_states, self.post_attn_layernorm_weight, self.rms_norm_eps)
        hidden_states = swiglu_mlp(hidden_states, self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight)
        hidden_states = residual + hidden_states

        return hidden_states

    def forward_decode_batched(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: KVCacheBatched,
        slot_indices: torch.Tensor,
        write_positions: torch.Tensor,
    ) -> torch.Tensor:
        """Forward pass for batched single-step decode (S=1 per sequence).

        Args:
            hidden_states: [B_active, 1, hidden_size]
            positions: [B_active, 1] position indices
            kv_cache: KVCacheBatched with per-slot storage
            slot_indices: [B_active] int64 — which cache slots correspond to each row
            write_positions: [B_active] int64 — position to write K/V (= seq_len before this step)

        Returns:
            [B_active, 1, hidden_size]
        """
        B, S, _ = hidden_states.shape  # S=1
        residual = hidden_states

        hidden_states = rmsnorm(hidden_states, self.input_layernorm_weight, self.rms_norm_eps)

        q = torch.nn.functional.linear(hidden_states, self.q_proj_weight)
        k = torch.nn.functional.linear(hidden_states, self.k_proj_weight)
        v = torch.nn.functional.linear(hidden_states, self.v_proj_weight)

        q = q.view(B, S, self.num_attention_heads, self.head_dim).transpose(1, 2)  # [B, H_q, 1, D]
        k = k.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)         # [B, H_kv, 1, D]
        v = v.view(B, S, self.num_kv_heads, self.head_dim).transpose(1, 2)

        if self.has_qk_norm and self.q_norm_weight is not None and self.k_norm_weight is not None:
            q_shape = q.shape
            k_shape = k.shape
            q = rmsnorm(q.reshape(-1, self.head_dim), self.q_norm_weight, self.rms_norm_eps).reshape(q_shape)
            k = rmsnorm(k.reshape(-1, self.head_dim), self.k_norm_weight, self.rms_norm_eps).reshape(k_shape)

        q, k = apply_rope(q, k, positions, theta=self.rope_theta)

        # Write this step's K/V into the cache (does not increment seq_lens)
        kv_cache.write_kv_decode(self.layer_idx, slot_indices, k, v, write_positions)

        # Attention seq_lens = write_positions + 1 (the position we just wrote is now valid)
        kv_after_write = (write_positions + 1).to(torch.int32)

        # Batched decode attention — reads directly from cache without gather
        attn_out = attention_decode_batched(
            q,
            kv_cache.cache[self.layer_idx, 0],  # [max_slots, H_kv, max_seq_len, D]
            kv_cache.cache[self.layer_idx, 1],
            slot_indices,
            kv_after_write,
            kv_group_size=self.kv_group_size,
        )  # [B_active, H_q, 1, D]

        attn_out = attn_out.transpose(1, 2).contiguous().reshape(B, S, self.num_attention_heads * self.head_dim)
        attn_out = torch.nn.functional.linear(attn_out, self.o_proj_weight)
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = rmsnorm(hidden_states, self.post_attn_layernorm_weight, self.rms_norm_eps)
        hidden_states = swiglu_mlp(hidden_states, self.gate_proj_weight, self.up_proj_weight, self.down_proj_weight)
        hidden_states = residual + hidden_states

        return hidden_states


class QwenModel:
    """Full Qwen3 decoder-only model."""

    def __init__(
        self,
        config: dict,
        dtype: torch.dtype,
        device: str,
        max_seq_len: int,
    ) -> None:
        self.config = config
        self.dtype = dtype
        self.device = device
        self.max_seq_len = max_seq_len

        # Parse config
        self.num_layers = config["num_hidden_layers"]
        self.num_attention_heads = config["num_attention_heads"]
        self.num_kv_heads = config.get("num_key_value_heads", self.num_attention_heads)
        self.hidden_size = config["hidden_size"]
        self.head_dim = config.get("head_dim", self.hidden_size // self.num_attention_heads)
        self.intermediate_size = config["intermediate_size"]
        self.vocab_size = config["vocab_size"]
        self.rms_norm_eps = config.get("rms_norm_eps", 1e-6)
        self.rope_theta = config.get("rope_theta", 1_000_000.0)
        self.tie_word_embeddings = config.get("tie_word_embeddings", True)

        # Check for Qwen3 Q/K norms
        arch = config.get("architectures", [""])[0]
        self.has_qk_norm = "Qwen3" in arch

        # Build layers
        self.layers = [
            QwenTransformerBlock(
                layer_idx=i,
                num_attention_heads=self.num_attention_heads,
                num_kv_heads=self.num_kv_heads,
                hidden_size=self.hidden_size,
                head_dim=self.head_dim,
                intermediate_size=self.intermediate_size,
                rms_norm_eps=self.rms_norm_eps,
                rope_theta=self.rope_theta,
                has_qk_norm=self.has_qk_norm,
            )
            for i in range(self.num_layers)
        ]

        # Weight placeholders
        self.embed_weight: torch.Tensor | None = None
        self.final_norm_weight: torch.Tensor | None = None
        self.lm_head_weight: torch.Tensor | None = None  # May be tied to embed_weight

        # KV cache (created on first reset)
        self.kv_cache: KVCache | None = None
        self.kv_cache_batched: KVCacheBatched | None = None

    def reset_cache(self) -> None:
        """Reset or create the KV cache."""
        self.kv_cache = KVCache(
            num_layers=self.num_layers,
            batch_size=1,  # V1: batch size 1 only
            num_kv_heads=self.num_kv_heads,
            max_seq_len=self.max_seq_len,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

    def reset_cache_batched(self, max_batch_size: int) -> None:
        """Create the batched KV cache for continuous batching."""
        self.kv_cache_batched = KVCacheBatched(
            num_layers=self.num_layers,
            max_slots=max_batch_size,
            num_kv_heads=self.num_kv_heads,
            max_seq_len=self.max_seq_len,
            head_dim=self.head_dim,
            dtype=self.dtype,
            device=self.device,
        )

    def load_weights(self, weights: dict[str, torch.Tensor]) -> None:
        """Load weights from a flat dict of safetensors-style named tensors.

        Maps HF weight names to internal structure.
        """
        self.embed_weight = weights["model.embed_tokens.weight"]
        self.final_norm_weight = weights["model.norm.weight"]

        # Tied embeddings: use embed_tokens if lm_head not present
        if "lm_head.weight" in weights:
            self.lm_head_weight = weights["lm_head.weight"]
        elif self.tie_word_embeddings:
            self.lm_head_weight = self.embed_weight
        else:
            raise KeyError("lm_head.weight not found and tie_word_embeddings is False")

        # Detect fp8 checkpoint by inspecting the first layer's q_proj dtype
        _fp8_key = "model.layers.0.self_attn.q_proj.weight"
        is_fp8 = (
            _fp8_key in weights
            and weights[_fp8_key].dtype == torch.float8_e4m3fn
        )

        for i, layer in enumerate(self.layers):
            prefix = f"model.layers.{i}"
            layer.input_layernorm_weight = weights[f"{prefix}.input_layernorm.weight"]
            layer.post_attn_layernorm_weight = weights[f"{prefix}.post_attention_layernorm.weight"]
            layer.q_proj_weight = weights[f"{prefix}.self_attn.q_proj.weight"]
            layer.k_proj_weight = weights[f"{prefix}.self_attn.k_proj.weight"]
            layer.v_proj_weight = weights[f"{prefix}.self_attn.v_proj.weight"]
            layer.o_proj_weight = weights[f"{prefix}.self_attn.o_proj.weight"]
            layer.gate_proj_weight = weights[f"{prefix}.mlp.gate_proj.weight"]
            layer.up_proj_weight = weights[f"{prefix}.mlp.up_proj.weight"]
            layer.down_proj_weight = weights[f"{prefix}.mlp.down_proj.weight"]

            # Qwen3 Q/K norms (optional)
            qn_key = f"{prefix}.self_attn.q_norm.weight"
            kn_key = f"{prefix}.self_attn.k_norm.weight"
            if qn_key in weights:
                layer.q_norm_weight = weights[qn_key]
            if kn_key in weights:
                layer.k_norm_weight = weights[kn_key]

            # FP8 scale inverses
            if is_fp8:
                layer.q_proj_scale_inv    = weights[f"{prefix}.self_attn.q_proj.weight_scale_inv"]
                layer.k_proj_scale_inv    = weights[f"{prefix}.self_attn.k_proj.weight_scale_inv"]
                layer.v_proj_scale_inv    = weights[f"{prefix}.self_attn.v_proj.weight_scale_inv"]
                layer.o_proj_scale_inv    = weights[f"{prefix}.self_attn.o_proj.weight_scale_inv"]
                layer.gate_proj_scale_inv = weights[f"{prefix}.mlp.gate_proj.weight_scale_inv"]
                layer.up_proj_scale_inv   = weights[f"{prefix}.mlp.up_proj.weight_scale_inv"]
                layer.down_proj_scale_inv = weights[f"{prefix}.mlp.down_proj.weight_scale_inv"]
                layer.is_fp8 = True

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        is_prefill: bool,
    ) -> torch.Tensor:
        """Full model forward pass.

        Args:
            input_ids: [B, S] token IDs
            positions: [B, S] position indices
            is_prefill: Prefill (True) or decode (False) mode

        Returns:
            Logits [B, S, vocab_size]
        """
        assert self.kv_cache is not None, "Call reset_cache() before forward()"

        hidden = embedding(input_ids, self.embed_weight)

        for layer in self.layers:
            hidden = layer.forward(hidden, positions, self.kv_cache, is_prefill)

        hidden = rmsnorm(hidden, self.final_norm_weight, self.rms_norm_eps)
        logits = lm_head(hidden, self.lm_head_weight)

        return logits

    def forward_decode_batched(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        slot_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Batched single-step decode forward pass.

        Args:
            token_ids: [B_active, 1] token IDs (last generated token per sequence).
            positions: [B_active, 1] current position indices.
            slot_indices: [B_active] int64 — KV cache slot for each sequence.

        Returns:
            Logits [B_active, 1, vocab_size].
        """
        assert self.kv_cache_batched is not None, "Call reset_cache_batched() before forward_decode_batched()"

        # Compute write positions once — all layers write at the same position
        write_positions = self.kv_cache_batched.get_write_positions(slot_indices)  # [B_active] int64

        hidden = embedding(token_ids, self.embed_weight)

        for layer in self.layers:
            hidden = layer.forward_decode_batched(
                hidden, positions, self.kv_cache_batched, slot_indices, write_positions
            )

        # Advance seq_lens once after all layers have written their K/V
        self.kv_cache_batched.advance_seq_lens(slot_indices)

        hidden = rmsnorm(hidden, self.final_norm_weight, self.rms_norm_eps)
        logits = lm_head(hidden, self.lm_head_weight)

        return logits
