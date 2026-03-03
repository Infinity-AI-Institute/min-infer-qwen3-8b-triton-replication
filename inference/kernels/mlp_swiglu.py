"""SwiGLU MLP helpers.

silu_mul dispatches to a fused Triton kernel for contiguous tensors (prefill)
and falls back to F.silu(gate, inplace=True).mul_(up) for non-contiguous tensors
(decode path, where gate/up come from gate_up.chunk(2,-1)).

Triton fused path: reads gate and up once each, writes silu(gate)*up to gate
in-place → 3 HBM ops vs 5 for the two-PyTorch-op sequence (1.67× bandwidth).
Non-contiguous fallback: still in-place on gate — CUDA-graph-safe.

silu_mul_fused: variant for the fused DeepGEMM prefill path, where gate and up
are packed as [T, 2*ff] from a single QKV-style GEMM output. Reads the interleaved
layout without any intermediate copy and writes a fresh [T, ff] output.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(gate_ptr, up_ptr, N: int, BLOCK_SIZE: tl.constexpr):
    """Fused SiLU + elementwise multiply.

    Computes silu(gate) * up and stores the result back into gate_ptr.
    3 HBM round-trips vs 5 for F.silu(gate, inplace=True).mul_(up).
    """
    pid  = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N

    gate = tl.load(gate_ptr + offs, mask=mask)
    up   = tl.load(up_ptr   + offs, mask=mask)

    g   = gate.to(tl.float32)
    u   = up.to(tl.float32)
    sig = 1.0 / (1.0 + tl.exp(-g))
    out = g * sig * u

    # Cast back to input dtype and store in-place
    _sample = tl.load(gate_ptr)
    tl.store(gate_ptr + offs, out.to(_sample.dtype), mask=mask)


def silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up, storing result in gate.

    Uses fused Triton kernel for contiguous tensors (3 HBM ops).
    Falls back to PyTorch in-place ops for non-contiguous tensors
    (decode CUDA-graph path where gate/up come from .chunk(2,-1)).
    """
    if gate.is_contiguous() and up.is_contiguous():
        N = gate.numel()
        BLOCK_SIZE = 1024
        grid = ((N + BLOCK_SIZE - 1) // BLOCK_SIZE,)
        _silu_mul_kernel[grid](gate, up, N, BLOCK_SIZE=BLOCK_SIZE)
        return gate
    # Non-contiguous fallback (decode path) — CUDA-graph-safe
    return F.silu(gate, inplace=True).mul_(up)


@triton.jit
def _silu_mul_fused_kernel(
    X_ptr,               # gate_up [T, ff2] contiguous (ff2 = 2 * ff)
    Out_ptr,             # output  [T, ff]  contiguous
    ff:  tl.constexpr,  # intermediate_size
    ff2: tl.constexpr,  # 2 * ff (row stride of gate_up)
    BLOCK_N: tl.constexpr,
):
    """Fused silu_mul over interleaved [T, 2*ff] gate_up tensor.

    Grid: (T, ceil(ff / BLOCK_N))
    Each program handles BLOCK_N output features for one token.
    Reads gate = X[:, :ff] and up = X[:, ff:] in one kernel launch,
    writes silu(gate) * up to Out[:, :ff].
    """
    token_idx = tl.program_id(0)
    feat_blk  = tl.program_id(1)

    offs = feat_blk * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = offs < ff

    gate_base = token_idx * ff2
    gate = tl.load(X_ptr + gate_base       + offs, mask=mask).to(tl.float32)
    up   = tl.load(X_ptr + gate_base + ff  + offs, mask=mask).to(tl.float32)

    sig = 1.0 / (1.0 + tl.exp(-gate))
    out = gate * sig * up

    _sample = tl.load(X_ptr)
    out_base = token_idx * ff
    tl.store(Out_ptr + out_base + offs, out.to(_sample.dtype), mask=mask)


def silu_mul_fused(gate_up: torch.Tensor) -> torch.Tensor:
    """Compute silu(gate) * up from a fused [T, 2*ff] gate_up tensor.

    For the DeepGEMM prefill path where gate and up come from a single
    fused GEMM output instead of two separate GEMMs. Reads the interleaved
    layout directly — no intermediate copy or split needed.

    Args:
        gate_up: Contiguous [T, 2*ff] bfloat16 tensor from a fused gate+up GEMM.

    Returns:
        Fresh contiguous [T, ff] tensor = silu(gate_up[:, :ff]) * gate_up[:, ff:].
    """
    assert gate_up.ndim == 2, f"gate_up must be 2D [T, 2*ff], got {gate_up.shape}"
    T, ff2 = gate_up.shape
    assert ff2 % 2 == 0, f"gate_up last dim must be even (2*ff), got {ff2}"
    ff = ff2 // 2

    gate_up_c = gate_up.contiguous()
    out = torch.empty(T, ff, dtype=gate_up.dtype, device=gate_up.device)

    BLOCK_N = min(1024, triton.next_power_of_2(ff))
    n_feat_blocks = triton.cdiv(ff, BLOCK_N)
    _silu_mul_fused_kernel[(T, n_feat_blocks)](
        gate_up_c, out, ff=ff, ff2=ff2, BLOCK_N=BLOCK_N,
    )
    return out


def swiglu_mlp(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """Full SwiGLU MLP forward pass.

    Computes: down_proj(silu(gate_proj(x)) * up_proj(x))
    """
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    return F.linear(silu_mul(gate, up), down_weight)
