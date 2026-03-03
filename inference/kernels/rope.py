"""Rotary Position Embedding (RoPE) with Triton kernel."""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _rope_kernel(
    X_ptr,
    Out_ptr,
    Pos_ptr,
    stride_x_bh,   # stride for the (batch*num_heads) dimension = S * D
    stride_pos_b,   # stride for batch in positions = S
    seq_len,
    num_heads,
    inv_theta_log,  # -log(theta), precomputed as runtime arg
    head_dim: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Apply rotary position embedding to one (batch, head, position) vector.

    Grid: (batch * num_heads * seq_len,)
    Each program processes head_dim elements for one head at one position.
    """
    pid = tl.program_id(0)
    seq_pos = pid % seq_len
    head = (pid // seq_len) % num_heads
    batch = pid // (seq_len * num_heads)

    # Load position value
    pos = tl.load(Pos_ptr + batch * stride_pos_b + seq_pos).to(tl.float32)

    offsets = tl.arange(0, HALF_DIM)

    # Frequency: 1 / (theta^(2i / head_dim)) = exp(2i/head_dim * inv_theta_log)
    freq = tl.exp(offsets.to(tl.float32) * (2.0 / head_dim) * inv_theta_log)
    angles = pos * freq

    cos_val = tl.cos(angles)
    sin_val = tl.sin(angles)

    # Base offset into X for this (batch, head, seq_pos)
    # Layout: [B, H, S, D] contiguous, so offset = ((batch*H + head)*S + seq_pos)*D
    base = (batch * num_heads + head) * stride_x_bh + seq_pos * head_dim

    # Load split-half pairs: (x[i], x[i + HALF_DIM]) for Qwen3 neox-style RoPE
    x_first  = tl.load(X_ptr + base + offsets).to(tl.float32)
    x_second = tl.load(X_ptr + base + HALF_DIM + offsets).to(tl.float32)

    # Rotate
    out_first  = x_first * cos_val - x_second * sin_val
    out_second = x_first * sin_val + x_second * cos_val

    # Store back
    out_base = (batch * num_heads + head) * stride_x_bh + seq_pos * head_dim
    _sample = tl.load(X_ptr + base)
    tl.store(Out_ptr + out_base + offsets,            out_first.to(_sample.dtype))
    tl.store(Out_ptr + out_base + HALF_DIM + offsets, out_second.to(_sample.dtype))


def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    positions: torch.Tensor,
    theta: float = 1_000_000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embedding to query and key tensors.

    Args:
        q: Query tensor [B, num_heads, S, head_dim].
        k: Key tensor [B, num_kv_heads, S, head_dim].
        positions: Position indices [B, S], integer tensor.
        theta: RoPE base frequency.

    Returns:
        Tuple of (rotated_q, rotated_k) with same shapes.
    """
    assert q.ndim == 4, f"q must be 4D [B,H,S,D], got {q.shape}"
    assert k.ndim == 4, f"k must be 4D [B,H,S,D], got {k.shape}"
    assert positions.ndim == 2, f"positions must be 2D [B,S], got {positions.shape}"
    assert q.shape[-1] == k.shape[-1], "q and k must have same head_dim"
    assert q.shape[-1] % 2 == 0, f"head_dim must be even, got {q.shape[-1]}"

    B, num_q_heads, S, head_dim = q.shape
    _, num_kv_heads, _, _ = k.shape
    HALF_DIM = head_dim // 2

    assert positions.shape == (B, S), f"positions shape {positions.shape} != expected ({B}, {S})"

    q_cont = q.contiguous()
    k_cont = k.contiguous()
    pos_cont = positions.contiguous()

    q_out = torch.empty_like(q_cont)
    k_out = torch.empty_like(k_cont)

    inv_theta_log = -math.log(theta)

    # For [B, H, S, D] contiguous layout, stride between seq positions within a head = S*D
    stride_x_bh = S * head_dim
    stride_pos_b = S

    # Launch kernel for q
    grid_q = (B * num_q_heads * S,)
    _rope_kernel[grid_q](
        q_cont, q_out, pos_cont,
        stride_x_bh=stride_x_bh,
        stride_pos_b=stride_pos_b,
        seq_len=S,
        num_heads=num_q_heads,
        inv_theta_log=inv_theta_log,
        head_dim=head_dim,
        HALF_DIM=HALF_DIM,
    )

    # Launch kernel for k
    grid_k = (B * num_kv_heads * S,)
    _rope_kernel[grid_k](
        k_cont, k_out, pos_cont,
        stride_x_bh=stride_x_bh,
        stride_pos_b=stride_pos_b,
        seq_len=S,
        num_heads=num_kv_heads,
        inv_theta_log=inv_theta_log,
        head_dim=head_dim,
        HALF_DIM=HALF_DIM,
    )

    return q_out, k_out


@triton.jit
def _rope_flat_kernel(
    X_ptr,
    Out_ptr,
    Pos_ptr,        # [total_tokens] int64
    num_heads,
    inv_theta_log,
    head_dim: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Apply RoPE to flat [total_tokens, num_heads, head_dim] tensor.

    Grid: (total_tokens * num_heads,)
    Avoids the permute+contiguous copies required by apply_rope's [B,H,S,D] layout.
    """
    pid       = tl.program_id(0)
    token_idx = pid // num_heads
    head_idx  = pid %  num_heads

    pos     = tl.load(Pos_ptr + token_idx).to(tl.float32)
    offsets = tl.arange(0, HALF_DIM)

    freq    = tl.exp(offsets.to(tl.float32) * (2.0 / head_dim) * inv_theta_log)
    angles  = pos * freq
    cos_val = tl.cos(angles)
    sin_val = tl.sin(angles)

    # [total_tokens, num_heads, head_dim] layout: token_idx * num_heads * head_dim + head_idx * head_dim
    base   = token_idx * num_heads * head_dim + head_idx * head_dim
    x_first  = tl.load(X_ptr + base + offsets).to(tl.float32)
    x_second = tl.load(X_ptr + base + HALF_DIM + offsets).to(tl.float32)

    out_first  = x_first * cos_val - x_second * sin_val
    out_second = x_first * sin_val + x_second * cos_val

    _sample = tl.load(X_ptr + base)
    tl.store(Out_ptr + base + offsets,            out_first.to(_sample.dtype))
    tl.store(Out_ptr + base + HALF_DIM + offsets, out_second.to(_sample.dtype))


def apply_rope_flat(
    x: torch.Tensor,    # [total_tokens, num_heads, head_dim]  (flat token layout)
    positions: torch.Tensor,  # [total_tokens] int64
    theta: float = 1_000_000.0,
) -> torch.Tensor:
    """Apply RoPE to a flat [T, H, D] tensor — no permute/contiguous copies needed.

    Replaces the permute → contiguous → apply_rope → permute → contiguous pattern
    in qwen_paged.py's forward_paged, saving ~66ms per prefill forward pass.
    """
    T, H, D  = x.shape
    HALF_DIM = D // 2

    x_cont   = x.contiguous()
    pos_cont = positions.contiguous()
    out      = torch.empty_like(x_cont)

    _rope_flat_kernel[(T * H,)](
        x_cont, out, pos_cont,
        num_heads=H,
        inv_theta_log=-math.log(theta),
        head_dim=D,
        HALF_DIM=HALF_DIM,
    )
    return out


@triton.jit
def _rope_flat_cached_kernel(
    X_ptr,
    Out_ptr,
    Pos_ptr,    # [total_tokens] int64
    cos_ptr,    # [max_seq_len, HALF_DIM] bf16 — precomputed
    sin_ptr,    # [max_seq_len, HALF_DIM] bf16 — precomputed
    num_heads,
    head_dim: tl.constexpr,
    HALF_DIM: tl.constexpr,
):
    """Apply RoPE using precomputed cos/sin tables — no transcendentals at runtime.

    Grid: (total_tokens * num_heads,)
    Eliminates tl.exp + tl.cos + tl.sin per program (~5× speedup vs on-the-fly).
    """
    pid       = tl.program_id(0)
    token_idx = pid // num_heads
    head_idx  = pid %  num_heads

    pos     = tl.load(Pos_ptr + token_idx).to(tl.int32)
    offsets = tl.arange(0, HALF_DIM)

    # Look up precomputed cos/sin — one cache line per token (shared across heads)
    cs_base = pos * HALF_DIM
    cos_val = tl.load(cos_ptr + cs_base + offsets).to(tl.float32)
    sin_val = tl.load(sin_ptr + cs_base + offsets).to(tl.float32)

    base   = token_idx * num_heads * head_dim + head_idx * head_dim
    x_first  = tl.load(X_ptr + base + offsets).to(tl.float32)
    x_second = tl.load(X_ptr + base + HALF_DIM + offsets).to(tl.float32)

    out_first  = x_first * cos_val - x_second * sin_val
    out_second = x_first * sin_val + x_second * cos_val

    _sample = tl.load(X_ptr + base)
    tl.store(Out_ptr + base + offsets,            out_first.to(_sample.dtype))
    tl.store(Out_ptr + base + HALF_DIM + offsets, out_second.to(_sample.dtype))


def apply_rope_flat_cached(
    x: torch.Tensor,           # [T, H, D]
    positions: torch.Tensor,   # [T] int64
    cos_table: torch.Tensor,   # [max_seq_len, HALF_DIM] bf16
    sin_table: torch.Tensor,   # [max_seq_len, HALF_DIM] bf16
) -> torch.Tensor:
    """Apply RoPE using precomputed cos/sin tables.

    Faster than apply_rope_flat for repeated calls with the same theta:
    eliminates tl.exp + tl.cos + tl.sin transcendentals by looking up
    a [max_seq_len, HALF_DIM] table computed once at model load time.
    CUDA-graph-safe: table pointers are static, grid is fixed for decode.
    """
    T, H, D  = x.shape
    HALF_DIM = D // 2

    x_cont   = x.contiguous()
    pos_cont = positions.contiguous()
    out      = torch.empty_like(x_cont)

    _rope_flat_cached_kernel[(T * H,)](
        x_cont, out, pos_cont, cos_table, sin_table,
        num_heads=H,
        head_dim=D,
        HALF_DIM=HALF_DIM,
    )
    return out
