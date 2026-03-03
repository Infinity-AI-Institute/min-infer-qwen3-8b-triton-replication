"""RMS Normalization — uses vLLM's fused CUDA kernel when available,
falls back to a Triton kernel otherwise.

vLLM's rms_norm runs ~4× faster than the Triton implementation at small
batch sizes (B=88) because it saturates more H100 SMs and avoids Triton
JIT scheduling overhead.

Computes: y = x * rsqrt(mean(x²) + eps) * weight
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Try to import vLLM's fused rms_norm op (installed on this machine).
try:
    from vllm import _custom_ops as _vllm_ops  # noqa: F401
    _VLLM_RMSNORM = True
except Exception:
    _VLLM_RMSNORM = False


@triton.jit
def _rmsnorm_kernel(
    X_ptr,
    W_ptr,
    Out_ptr,
    N: tl.constexpr,
    eps: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """Triton kernel for RMS normalization over the last dimension.

    Each program instance processes one row of N elements.
    """
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_SIZE)
    mask = offsets < N

    x = tl.load(X_ptr + row * N + offsets, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W_ptr + offsets, mask=mask, other=0.0).to(tl.float32)

    # Compute RMS: sqrt(mean(x^2) + eps)
    x_sq = x * x
    variance = tl.sum(x_sq, axis=0) / N
    rrms = 1.0 / tl.sqrt(variance + eps)

    out = x * rrms * w
    # Cast back to input dtype
    _sample = tl.load(X_ptr + row * N)
    tl.store(Out_ptr + row * N + offsets, out.to(_sample.dtype), mask=mask)


def _rmsnorm_triton(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    orig_shape = x.shape
    x_flat = x.reshape(-1, x.shape[-1])
    N = x_flat.shape[1]
    out = torch.empty_like(x_flat)
    BLOCK_SIZE = triton.next_power_of_2(N)
    _rmsnorm_kernel[(x_flat.shape[0],)](
        x_flat, weight, out,
        N=N, eps=eps, BLOCK_SIZE=BLOCK_SIZE,
    )
    return out.reshape(orig_shape)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Apply RMS normalization.

    Args:
        x: Input tensor of shape [*, hidden_size].
        weight: Scale weights of shape [hidden_size], must be bfloat16 when x is bfloat16.
        eps: Epsilon for numerical stability.

    Returns:
        Normalized tensor, same shape and dtype as x.
    """
    assert x.shape[-1] == weight.shape[0], (
        f"Last dim of x ({x.shape[-1]}) must match weight dim ({weight.shape[0]})"
    )
    assert weight.ndim == 1, f"Weight must be 1D, got shape {weight.shape}"

    if _VLLM_RMSNORM and x.is_contiguous() and weight.dtype == x.dtype:
        orig_shape = x.shape
        x_flat = x.reshape(-1, x.shape[-1])
        out = torch.empty_like(x_flat)
        _vllm_ops.rms_norm(out, x_flat, weight, eps)
        return out.reshape(orig_shape)

    return _rmsnorm_triton(x, weight, eps)
