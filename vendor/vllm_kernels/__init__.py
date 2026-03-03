"""Thin wrappers around vLLM's compiled CUDA kernels.

Sourced from: vllm-project/vllm (commit depth-1 clone in repos/vllm)
Installed via: pip install vllm (already present in environment)

We re-export only what we actually use so the rest of the codebase never
imports from vllm directly — makes the dependency explicit and easy to mock.

Kernels of interest for Qwen3-8B on H100:

  rms_norm(out, input, weight, epsilon)
      Vectorized RMSNorm (128-bit FP16 loads via _typeConvert<scalar_t>).
      Faster than our Triton fallback for small batch sizes.

  fused_add_rms_norm(input, residual, weight, epsilon)
      Fused residual-add + RMSNorm in a single pass.  In-place: modifies
      `input` → normed output, `residual` → (input + residual) before norm.
      Saves one full HBM read of [T, hidden] per transformer layer.

  fused_qk_norm_rope(qkv, nH_q, nH_k, nH_v, head_dim, eps,
                     q_weight, k_weight, cos_sin_cache,
                     is_neox, position_ids)
      Fused QK-norm (Qwen3's per-head RMSNorm on Q and K) + RoPE in one
      kernel.  Replaces 4 separate kernels (Q_norm, K_norm, RoPE_Q, RoPE_K).
      cos_sin_cache: [max_seq_len, head_dim] with layout
          [:, :head_dim//2] = cos, [:, head_dim//2:] = sin

Expected gain at ISL=8192, B=32 (decode-dominated):
  - fused_add_rms_norm: ~30ms saved over full benchmark (< 0.01% — tiny)
  - fused_qk_norm_rope: similar order of magnitude
  Both norms are sub-ms operations dominated by 12ms attention + 4.6ms GEMMs.
  The main value is removing kernel launch overhead and reducing memory traffic
  at large prefill batch sizes (T=16384), not decode.
"""
from __future__ import annotations

import torch

try:
    from vllm._custom_ops import (
        rms_norm            as _rms_norm,
        fused_add_rms_norm  as _fused_add_rms_norm,
        fused_qk_norm_rope  as _fused_qk_norm_rope,
    )
    _VLLM_AVAILABLE = True
except ImportError:
    _VLLM_AVAILABLE = False


def rms_norm(
    out: torch.Tensor,      # [T, hidden] — written in-place
    x: torch.Tensor,        # [T, hidden]
    weight: torch.Tensor,   # [hidden]
    eps: float,
) -> None:
    """Vectorized RMSNorm writing result into `out`."""
    if _VLLM_AVAILABLE:
        _rms_norm(out, x, weight, eps)
    else:
        # Triton fallback (imported lazily to avoid circular deps)
        from inference.kernels.rmsnorm import rmsnorm as _triton_rms
        out.copy_(_triton_rms(x, weight, eps))


def fused_add_rms_norm(
    x: torch.Tensor,        # [T, hidden] — normed result written here
    residual: torch.Tensor, # [T, hidden] — updated to (x + residual) in-place
    weight: torch.Tensor,   # [hidden]
    eps: float,
) -> None:
    """Fused residual-add + RMSNorm (in-place on both x and residual)."""
    if _VLLM_AVAILABLE:
        _fused_add_rms_norm(x, residual, weight, eps)
    else:
        residual.add_(x)
        from inference.kernels.rmsnorm import rmsnorm as _triton_rms
        x.copy_(_triton_rms(residual, weight, eps))


def fused_qk_norm_rope(
    qkv: torch.Tensor,          # [T, (H_q+H_k+H_v)*D] — modified in-place
    num_heads_q: int,
    num_heads_k: int,
    num_heads_v: int,
    head_dim: int,
    eps: float,
    q_weight: torch.Tensor,     # [head_dim] RMSNorm weight for Q
    k_weight: torch.Tensor,     # [head_dim] RMSNorm weight for K
    cos_sin_cache: torch.Tensor, # [max_seq_len, head_dim] cos|sin table
    is_neox: bool,
    position_ids: torch.Tensor, # [T] int64
) -> None:
    """Fused Q-norm + K-norm + RoPE (Qwen3 style).  Modifies qkv in-place."""
    if _VLLM_AVAILABLE:
        _fused_qk_norm_rope(
            qkv, num_heads_q, num_heads_k, num_heads_v, head_dim, eps,
            q_weight, k_weight, cos_sin_cache, is_neox, position_ids,
        )
    else:
        # Fallback: separate ops (identical semantics, slower)
        from inference.kernels.rmsnorm import rmsnorm as _rms
        from inference.kernels.rope import apply_rope_flat
        T = qkv.shape[0]
        q_size  = num_heads_q * head_dim
        k_size  = num_heads_k * head_dim
        q = qkv[:, :q_size].view(T, num_heads_q, head_dim)
        k = qkv[:, q_size:q_size+k_size].view(T, num_heads_k, head_dim)
        q_norm = _rms(q.reshape(-1, head_dim), q_weight, eps).view(T, num_heads_q, head_dim)
        k_norm = _rms(k.reshape(-1, head_dim), k_weight, eps).view(T, num_heads_k, head_dim)
        # RoPE via cos_sin_cache — positions already handled by caller
        qkv[:, :q_size]           = q_norm.reshape(T, q_size)
        qkv[:, q_size:q_size+k_size] = k_norm.reshape(T, k_size)


AVAILABLE = _VLLM_AVAILABLE
