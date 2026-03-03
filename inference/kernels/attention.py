"""Grouped-Query Attention (GQA) with Triton kernel for causal self-attention.

Correctness-first implementation: one program per (batch*head, query_position).
Accumulation in float32 for numerical stability via online softmax.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _attention_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    scale,
    seq_len_q,
    seq_len_kv,
    head_dim: tl.constexpr,
    is_causal: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    """Compute attention for one (batch*head, query_position).

    Grid: (num_bh * seq_len_q,)
    Each program computes attention for one query vector against all KV entries.

    Input layout (after flatten): Q[bh, S_q, D], K[bh, S_kv, D], V[bh, S_kv, D]
    """
    pid = tl.program_id(0)
    q_pos = pid % seq_len_q
    bh = pid // seq_len_q

    d_offsets = tl.arange(0, head_dim)

    # Load query vector: Q[bh, q_pos, :] → [head_dim]
    q_base = bh * seq_len_q * head_dim + q_pos * head_dim
    q = tl.load(Q_ptr + q_base + d_offsets).to(tl.float32)

    # Online softmax state
    acc = tl.zeros([head_dim], dtype=tl.float32)
    max_score = float("-inf")
    sum_exp = 0.0

    # Determine valid KV range for causal masking
    if is_causal:
        # For decode: S_q=1, S_kv=N → offset = N-1, kv_end = N
        # For prefill: S_q=S_kv=S → offset = 0, kv_end for pos i = i+1
        offset = seq_len_kv - seq_len_q
        kv_limit = offset + q_pos + 1
    else:
        kv_limit = seq_len_kv

    # K/V base for this bh
    kv_base = bh * seq_len_kv * head_dim

    # Iterate over KV positions in blocks
    for kv_start in range(0, seq_len_kv, KV_BLOCK):
        kv_offsets = kv_start + tl.arange(0, KV_BLOCK)
        kv_mask = kv_offsets < kv_limit

        # Load K block: [KV_BLOCK, head_dim]
        k_ptrs = K_ptr + kv_base + kv_offsets[:, None] * head_dim + d_offsets[None, :]
        k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        # Compute scores: dot(q, k_i) * scale for each kv position → [KV_BLOCK]
        scores = tl.sum(q[None, :] * k, axis=1) * scale

        # Mask invalid positions
        scores = tl.where(kv_mask, scores, float("-inf"))

        # Online softmax: update running max, rescale accumulator
        block_max = tl.max(scores, axis=0)
        new_max = tl.maximum(max_score, block_max)
        correction = tl.exp(max_score - new_max)
        exp_scores = tl.exp(scores - new_max)

        # Load V block: [KV_BLOCK, head_dim]
        v_ptrs = V_ptr + kv_base + kv_offsets[:, None] * head_dim + d_offsets[None, :]
        v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        # Update accumulator
        acc = acc * correction + tl.sum(exp_scores[:, None] * v, axis=0)
        sum_exp = sum_exp * correction + tl.sum(exp_scores, axis=0)
        max_score = new_max

    # Normalize
    out = acc / tl.maximum(sum_exp, 1e-6)

    # Store output: Out[bh, q_pos, :]
    out_base = bh * seq_len_q * head_dim + q_pos * head_dim
    # Cast back to input dtype
    _sample = tl.load(Q_ptr + q_base)
    tl.store(Out_ptr + out_base + d_offsets, out.to(_sample.dtype))


def attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    scale: float | None = None,
) -> torch.Tensor:
    """Compute scaled dot-product attention with optional causal masking.

    For GQA: K and V should already be expanded to match Q's head count
    (via repeat_kv before calling this function).

    Args:
        q: Query tensor [B, H, S_q, D].
        k: Key tensor [B, H, S_kv, D].
        v: Value tensor [B, H, S_kv, D].
        is_causal: Apply causal (lower-triangular) masking.
        scale: Attention scale factor. Defaults to 1/sqrt(D).

    Returns:
        Attention output [B, H, S_q, D].
    """
    assert q.ndim == 4, f"q must be 4D, got {q.shape}"
    assert k.ndim == 4, f"k must be 4D, got {k.shape}"
    assert v.ndim == 4, f"v must be 4D, got {v.shape}"
    assert q.shape[0] == k.shape[0] == v.shape[0], "Batch dims must match"
    assert q.shape[1] == k.shape[1] == v.shape[1], "Head dims must match (expand KV before calling)"
    assert k.shape[2] == v.shape[2], "KV sequence lengths must match"
    assert q.shape[3] == k.shape[3] == v.shape[3], "Head dims must match"

    B, H, S_q, D = q.shape
    S_kv = k.shape[2]

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    # Flatten B*H into one dimension for kernel grid
    q_flat = q.contiguous().reshape(B * H, S_q, D)
    k_flat = k.contiguous().reshape(B * H, S_kv, D)
    v_flat = v.contiguous().reshape(B * H, S_kv, D)
    out_flat = torch.empty_like(q_flat)

    num_bh = B * H
    num_programs = num_bh * S_q
    KV_BLOCK = min(triton.next_power_of_2(S_kv), 128)

    _attention_kernel[(num_programs,)](
        q_flat, k_flat, v_flat, out_flat,
        scale=scale,
        seq_len_q=S_q,
        seq_len_kv=S_kv,
        head_dim=D,
        is_causal=is_causal,
        KV_BLOCK=KV_BLOCK,
    )

    return out_flat.reshape(B, H, S_q, D)


@triton.jit
def _attention_decode_batched_kernel(
    Q_ptr, K_cache_ptr, V_cache_ptr, Out_ptr,
    SlotIds_ptr,
    SeqLens_ptr,
    scale,
    H_q, H_kv,
    kv_group_size,
    max_slots, max_seq_len,
    head_dim: tl.constexpr,
    KV_BLOCK: tl.constexpr,
):
    """Batched decode attention with per-sequence KV limits and slot-indexed cache.

    Grid: (B_active * H_q,) — one program per (active_batch_item, q_head).
    Q layout: [B_active, H_q, head_dim]  (S_q=1 always for decode)
    K/V cache layout: [max_slots, H_kv, max_seq_len, head_dim]
    """
    pid = tl.program_id(0)
    b = pid // H_q
    h_q = pid % H_q
    h_kv = h_q // kv_group_size

    slot = tl.load(SlotIds_ptr + b)
    kv_limit = tl.load(SeqLens_ptr + b)

    d_offsets = tl.arange(0, head_dim)

    # Load Q[b, h_q, :] — single query vector
    q_base = (b * H_q + h_q) * head_dim
    q = tl.load(Q_ptr + q_base + d_offsets).to(tl.float32)

    # KV base in cache: cache[slot, h_kv, :, :]
    # Strides: slot * H_kv * max_seq_len * head_dim + h_kv * max_seq_len * head_dim
    kv_slot_stride = H_kv * max_seq_len * head_dim
    kv_head_stride = max_seq_len * head_dim
    kv_base = slot * kv_slot_stride + h_kv * kv_head_stride

    acc = tl.zeros([head_dim], dtype=tl.float32)
    max_score = float("-inf")
    sum_exp = 0.0

    for kv_start in range(0, max_seq_len, KV_BLOCK):
        kv_offsets = kv_start + tl.arange(0, KV_BLOCK)
        kv_mask = kv_offsets < kv_limit

        k_ptrs = K_cache_ptr + kv_base + kv_offsets[:, None] * head_dim + d_offsets[None, :]
        k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        scores = tl.sum(q[None, :] * k, axis=1) * scale
        scores = tl.where(kv_mask, scores, float("-inf"))

        block_max = tl.max(scores, axis=0)
        new_max = tl.maximum(max_score, block_max)
        correction = tl.exp(max_score - new_max)
        exp_scores = tl.exp(scores - new_max)

        v_ptrs = V_cache_ptr + kv_base + kv_offsets[:, None] * head_dim + d_offsets[None, :]
        v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        acc = acc * correction + tl.sum(exp_scores[:, None] * v, axis=0)
        sum_exp = sum_exp * correction + tl.sum(exp_scores, axis=0)
        max_score = new_max

    out = acc / tl.maximum(sum_exp, 1e-6)

    out_base = (b * H_q + h_q) * head_dim
    _sample = tl.load(Q_ptr + q_base)
    tl.store(Out_ptr + out_base + d_offsets, out.to(_sample.dtype))


def attention_decode_batched(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    kv_group_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Batched single-step decode attention using a slot-indexed KV cache.

    Args:
        q: [B_active, H_q, 1, D] — one query per active sequence.
        k_cache: [max_slots, H_kv, max_seq_len, D] — full KV cache.
        v_cache: [max_slots, H_kv, max_seq_len, D]
        slot_ids: [B_active] int32/int64 — cache slot for each active sequence.
        seq_lens: [B_active] int32 — valid KV length for each active sequence.
        kv_group_size: H_q // H_kv for GQA.
        scale: Attention scale. Defaults to 1/sqrt(D).

    Returns:
        [B_active, H_q, 1, D]
    """
    assert q.shape[2] == 1, f"Expected S_q=1 for decode, got {q.shape[2]}"
    B, H_q, _, D = q.shape
    max_slots, H_kv, max_seq_len, _ = k_cache.shape

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    # Flatten S_q=1: [B, H_q, D]
    q_flat = q.contiguous().squeeze(2)
    out_flat = torch.empty_like(q_flat)

    KV_BLOCK = min(triton.next_power_of_2(max_seq_len), 128)

    _attention_decode_batched_kernel[(B * H_q,)](
        q_flat, k_cache.contiguous(), v_cache.contiguous(), out_flat,
        slot_ids.to(torch.int32),
        seq_lens.to(torch.int32),
        scale=scale,
        H_q=H_q,
        H_kv=H_kv,
        kv_group_size=kv_group_size,
        max_slots=max_slots,
        max_seq_len=max_seq_len,
        head_dim=D,
        KV_BLOCK=KV_BLOCK,
    )

    return out_flat.unsqueeze(2)
