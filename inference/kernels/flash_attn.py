"""Flash attention kernels for paged inference.

Kernels:
1. write_kv_to_blocks              — scatter new K/V tokens into paged physical blocks
2. flash_attn_varlen_prefill       — FlashAttention-2 for fresh prefill (S_q == S_kv)
3. paged_flash_attn_decode         — paged flash decode with block tables (Triton)
3b. paged_flash_attn_decode_splitk — split-K variant (better SM occupancy)
3c. paged_flash_attn_decode_tma    — TMA double-buffered variant stub (falls back to split-K)
3d. paged_flash_attn_decode_fi     — FlashInfer backend (production-grade, ~2× faster)
4. flash_attn_chunked_prefill      — FlashAttention-2 for continuation chunks
"""
from __future__ import annotations

import math

import torch
import triton
import triton.language as tl

# ── FlashInfer backend (optional, H100 production path) ──────────────────────
try:
    import flashinfer as _fi
    _FLASHINFER_AVAILABLE = True
except ImportError:
    _FLASHINFER_AVAILABLE = False

# ── Gluon TMA imports (H100 only, guarded) ───────────────────────────────────
try:
    from triton.experimental import gluon
    from triton.experimental.gluon import language as gl
    from triton.experimental.gluon.language._layouts import (
        NVMMASharedLayout, AutoLayout,
    )
    from triton.experimental.gluon.language.nvidia.hopper import (
        mbarrier as _hmb,
        tma as _htma,
    )
    from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
    _GLUON_AVAILABLE = True
except Exception:
    _GLUON_AVAILABLE = False

# ── FlashAttention-3 (via vllm.vllm_flash_attn) — used for fp8 paged prefill ─
try:
    from vllm.vllm_flash_attn import flash_attn_varlen_func as _fa3_varlen_func
    _FA3_AVAILABLE = True
except ImportError:
    _fa3_varlen_func = None
    _FA3_AVAILABLE = False

# ── FA3 decode scheduler metadata (for CUDA-graph-compatible decode planning) ─
try:
    from vllm.vllm_flash_attn import get_scheduler_metadata as _fa3_get_scheduler_meta
    _FA3_DECODE_AVAILABLE = _FA3_AVAILABLE
except (ImportError, AttributeError):
    _fa3_get_scheduler_meta = None
    _FA3_DECODE_AVAILABLE = False


# ── 1. write_kv_to_blocks ────────────────────────────────────────────────────

@triton.jit
def _write_kv_blocks_kernel(
    K_ptr, V_ptr,
    KeyCache_ptr, ValCache_ptr,
    TokenToSeq_ptr,
    TokenPositions_ptr,
    BlockTables_ptr,
    num_seqs, max_blocks_per_seq,
    block_size,
    H_kv, head_dim: tl.constexpr,
):
    """Scatter K/V for one token into the paged KV cache (NHD layout).

    Grid: (total_tokens,)
    K, V layout: [total_tokens, H_kv, head_dim]
    KeyCache, ValCache layout: [total_blocks, block_size, H_kv, head_dim]  <- NHD
    """
    token_idx = tl.program_id(0)
    seq_idx = tl.load(TokenToSeq_ptr + token_idx)
    pos = tl.load(TokenPositions_ptr + token_idx)

    block_in_seq = pos // block_size
    slot_in_block = pos % block_size

    # Look up physical block ID
    bt_offset = seq_idx * max_blocks_per_seq + block_in_seq
    block_id = tl.load(BlockTables_ptr + bt_offset)

    d_offsets = tl.arange(0, head_dim)

    for h in range(H_kv):
        # K source: K_ptr[token_idx, h, :]
        k_src = K_ptr + token_idx * H_kv * head_dim + h * head_dim + d_offsets
        k_vals = tl.load(k_src)

        # K dest: KeyCache[block_id, slot_in_block, h, :]  <- NHD
        k_dst = KeyCache_ptr + block_id * block_size * H_kv * head_dim \
                + slot_in_block * H_kv * head_dim \
                + h * head_dim + d_offsets
        tl.store(k_dst, k_vals)

        # V source: V_ptr[token_idx, h, :]
        v_src = V_ptr + token_idx * H_kv * head_dim + h * head_dim + d_offsets
        v_vals = tl.load(v_src)

        # V dest: ValCache[block_id, slot_in_block, h, :]  <- NHD
        v_dst = ValCache_ptr + block_id * block_size * H_kv * head_dim \
                + slot_in_block * H_kv * head_dim \
                + h * head_dim + d_offsets
        tl.store(v_dst, v_vals)


def write_kv_to_blocks(
    layer_idx: int,
    k: torch.Tensor,
    v: torch.Tensor,
    key_cache: torch.Tensor,
    val_cache: torch.Tensor,
    token_to_seq: torch.Tensor,
    token_positions: torch.Tensor,
    block_tables: torch.Tensor,
    block_size: int,
) -> None:
    """Scatter new K/V tokens into paged physical blocks.

    Args:
        layer_idx: Which layer's cache to update.
        k: [total_tokens, H_kv, head_dim]
        v: [total_tokens, H_kv, head_dim]
        key_cache: [num_layers, total_blocks, block_size, H_kv, head_dim]  (NHD)
        val_cache: same
        token_to_seq: [total_tokens] int32 — which sequence each token belongs to
        token_positions: [total_tokens] int32 — absolute position of each token
        block_tables: [num_seqs, max_blocks_per_seq] int32
        block_size: tokens per block
    """
    total_tokens, H_kv, head_dim = k.shape
    num_seqs, max_blocks_per_seq = block_tables.shape

    assert k.is_contiguous() and v.is_contiguous()

    # DEBUG: validate inputs to catch illegal-memory-access root cause
    _DEBUG_KV_WRITE = False  # set True to enable bounds checking (adds GPU-CPU sync)
    if _DEBUG_KV_WRITE and not torch.cuda.is_current_stream_capturing():
        total_blocks = key_cache.shape[1]
        bt32 = block_tables.to(torch.int32)
        min_bt = bt32.min().item()
        max_bt = bt32.max().item()
        t2s = token_to_seq.to(torch.int32)
        max_t2s = t2s[:total_tokens].max().item() if total_tokens > 0 else -1
        tp = token_positions.to(torch.int32)
        max_tp = tp[:total_tokens].max().item() if total_tokens > 0 else -1
        max_bin = max_tp // block_size if total_tokens > 0 else 0
        print(f"[DBG write_kv layer={layer_idx}] T={total_tokens} num_seqs={num_seqs} "
              f"max_blocks={max_blocks_per_seq} total_blocks={total_blocks} "
              f"bt=[{min_bt},{max_bt}] max_tok2seq={max_t2s} max_pos={max_tp} max_bin={max_bin}")
        assert min_bt >= 0, f"block_tables has -1: min={min_bt}"
        assert max_bt < total_blocks, f"block_tables OOB: max={max_bt} total_blocks={total_blocks}"
        assert max_t2s < num_seqs, f"tok2seq OOB: max={max_t2s} num_seqs={num_seqs}"
        assert max_bin < max_blocks_per_seq, f"block_in_seq OOB: max_pos={max_tp} block_in_seq={max_bin} max_blocks={max_blocks_per_seq}"

    _write_kv_blocks_kernel[(total_tokens,)](
        k, v,
        key_cache[layer_idx], val_cache[layer_idx],
        token_to_seq.to(torch.int32),
        token_positions.to(torch.int32),
        block_tables.to(torch.int32),
        num_seqs=num_seqs,
        max_blocks_per_seq=max_blocks_per_seq,
        block_size=block_size,
        H_kv=H_kv,
        head_dim=head_dim,
    )


# ── 1b. split_qkv ────────────────────────────────────────────────────────────
#
# iter56: Replace 3×.contiguous() strided copies with a single Triton kernel
# that reads the fused qkv [T, H+2*KV] tensor once and writes separate contiguous
# q [T, H], k [T, KV], v [T, KV] outputs.
#
# The 3×.contiguous() pattern is only 49% HBM efficient because each copy does a
# strided read (reading H or KV elements per row from a W-wide buffer, skipping
# the rest). The Triton kernel reads each row once in a single sequential pass
# and fans out to three output buffers, achieving ~82% HBM efficiency.
#
# Benchmark at T=90112, H=4096, KV=1024:
#   3×.contiguous(): 1.339 ms   (2214 MB at 49% BW eff.)
#   split_qkv:       0.764 ms   (2088 MB at 82% BW eff.)
#   Savings: 0.575 ms/layer/step × 36 layers × 40 prefill steps ≈ +830 ms (+0.41%)

@triton.jit
def _split_qkv_kernel(
    QKV_ptr,        # [T, W] bfloat16, row-major, W = H + 2*KV
    Q_ptr,          # [T, H] bfloat16 output (contiguous)
    K_ptr,          # [T, KV] bfloat16 output (contiguous)
    V_ptr,          # [T, KV] bfloat16 output (contiguous)
    W:  tl.constexpr,   # = H + 2*KV (total width of qkv row)
    H:  tl.constexpr,   # q_size
    KV: tl.constexpr,   # kv_size
    T:  tl.constexpr,   # total tokens (rounded up to multiple of BLOCK_T)
    T_actual,           # actual number of tokens (for masking)
    BLOCK_T: tl.constexpr,  # tokens per program (=4 for optimal BW at T=90112)
    BLOCK_D: tl.constexpr,  # elements per tile along D axis (=128)
):
    """Each program handles BLOCK_T rows × BLOCK_D columns of qkv.

    Grid: (CDIV(T, BLOCK_T), CDIV(W, BLOCK_D))

    The D-axis loop tile covers W=H+2*KV elements.  Depending on which column
    range [d_start, d_start+BLOCK_D) falls in, it writes to Q, K, or V.
    """
    t_start = tl.program_id(0) * BLOCK_T
    d_start = tl.program_id(1) * BLOCK_D

    t_offs = t_start + tl.arange(0, BLOCK_T)   # [BLOCK_T]
    d_offs = d_start + tl.arange(0, BLOCK_D)   # [BLOCK_D]

    mask_t = t_offs < T_actual
    mask_d = d_offs < W

    # Sequential read of qkv tile — achieves near-peak HBM bandwidth
    ptrs = QKV_ptr + t_offs[:, None] * W + d_offs[None, :]
    vals = tl.load(ptrs, mask=mask_t[:, None] & mask_d[None, :], other=0.0)

    # Fan out to Q, K, V based on column range
    in_q = d_offs < H
    in_k = (d_offs >= H) & (d_offs < H + KV)
    in_v = d_offs >= H + KV

    # Write Q columns (d_offs < H)
    q_mask = mask_t[:, None] & in_q[None, :]
    tl.store(Q_ptr + t_offs[:, None] * H + d_offs[None, :], vals, mask=q_mask)

    # Write K columns (H <= d_offs < H+KV)
    k_d = d_offs - H
    k_mask = mask_t[:, None] & in_k[None, :]
    tl.store(K_ptr + t_offs[:, None] * KV + k_d[None, :], vals, mask=k_mask)

    # Write V columns (d_offs >= H+KV)
    v_d = d_offs - H - KV
    v_mask = mask_t[:, None] & in_v[None, :]
    tl.store(V_ptr + t_offs[:, None] * KV + v_d[None, :], vals, mask=v_mask)


def split_qkv(
    qkv: torch.Tensor,   # [T, H + 2*KV] bfloat16
    q_size: int,          # H = num_q_heads * head_dim
    kv_size: int,         # KV = num_kv_heads * head_dim
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split fused qkv into separate contiguous q, k, v tensors.

    Reads qkv once with a single sequential pass.  43% faster than
    3×.contiguous() at T=90112 (0.764 ms vs 1.339 ms).

    Returns:
        (q [T, q_size], k [T, kv_size], v [T, kv_size]) — all contiguous bf16.
    """
    T_val = qkv.shape[0]
    W = q_size + 2 * kv_size
    assert qkv.shape[1] == W, f"qkv width {qkv.shape[1]} != q_size+2*kv_size={W}"

    q_out = torch.empty(T_val, q_size,  dtype=qkv.dtype, device=qkv.device)
    k_out = torch.empty(T_val, kv_size, dtype=qkv.dtype, device=qkv.device)
    v_out = torch.empty(T_val, kv_size, dtype=qkv.dtype, device=qkv.device)

    BLOCK_T = 4    # optimal for T~90112 (well-tiled, low per-token overhead)
    BLOCK_D = 128  # one Triton BLOCK_D = 128 bf16 elements = 256 bytes (TMA-friendly)
    T_rounded = triton.cdiv(T_val, BLOCK_T) * BLOCK_T  # for tl.constexpr
    grid = (triton.cdiv(T_val, BLOCK_T), triton.cdiv(W, BLOCK_D))

    _split_qkv_kernel[grid](
        qkv, q_out, k_out, v_out,
        W=W, H=q_size, KV=kv_size,
        T=T_rounded, T_actual=T_val,
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
    )
    return q_out, k_out, v_out


# ── 1c. split_qkv_cast_fp8 ───────────────────────────────────────────────────
#
# iter57: Fused split + fp8 cast for the decode CUDA graph path.
#
# Current decode path per layer (fp8 + FA3):
#   3×.contiguous()  [split bf16 qkv → q,k,v]     — 3 kernel launches
#   k.to(fp8)                                       — 1 kernel launch
#   v.to(fp8)                                       — 1 kernel launch
#   q.to(fp8)  [inside fa3_paged_decode_fp8]        — 1 kernel launch
#   Total: 6 extra kernel launches per layer per decode step
#
# This kernel reads qkv [B, W] bf16 once and writes q_fp8 [B, H],
# k_fp8 [B, KV], v_fp8 [B, KV] — all float8_e4m3fn — in a single pass.
# 6 kernel launches → 1, saving ~5×3μs = 15μs per layer per step.
#
# At W=H+2*KV=6144 with H=4096 and KV=1024 (multiples of BLOCK_D=128),
# every program tile falls entirely within one output region (Q, K, or V).
# No wasted stores; all masks evaluate uniformly per program.

@triton.jit
def _split_qkv_cast_fp8_kernel(
    QKV_ptr,        # [T, W] bfloat16, row-major, W = H + 2*KV
    Q_fp8_ptr,      # [T, H] float8_e4m3fn output (contiguous)
    K_fp8_ptr,      # [T, KV] float8_e4m3fn output (contiguous)
    V_fp8_ptr,      # [T, KV] float8_e4m3fn output (contiguous)
    W:  tl.constexpr,   # = H + 2*KV (total width of qkv row)
    H:  tl.constexpr,   # q_size  (must be multiple of BLOCK_D)
    KV: tl.constexpr,   # kv_size (must be multiple of BLOCK_D)
    T_actual,           # actual number of tokens (for masking)
    BLOCK_T: tl.constexpr,  # tokens per program
    BLOCK_D: tl.constexpr,  # elements per tile along D axis (=128)
):
    """Each program handles BLOCK_T rows × BLOCK_D columns.

    Grid: (CDIV(T, BLOCK_T), CDIV(W, BLOCK_D))

    Because H and KV are multiples of BLOCK_D, every tile falls entirely
    within the Q, K, or V output region — no cross-region partial tiles.
    """
    t_start = tl.program_id(0) * BLOCK_T
    d_start = tl.program_id(1) * BLOCK_D

    t_offs = t_start + tl.arange(0, BLOCK_T)   # [BLOCK_T]
    d_offs = d_start + tl.arange(0, BLOCK_D)   # [BLOCK_D]

    mask_t = t_offs < T_actual
    mask_d = d_offs < W

    # Load bf16 qkv tile (sequential read — near-peak HBM bandwidth)
    ptrs = QKV_ptr + t_offs[:, None] * W + d_offs[None, :]
    vals = tl.load(ptrs, mask=mask_t[:, None] & mask_d[None, :], other=0.0)

    # Cast bf16 → fp8 (simple saturation, no per-group scale)
    vals_fp8 = vals.to(tl.float8e4nv)

    in_q = d_offs < H
    in_k = (d_offs >= H) & (d_offs < H + KV)
    in_v = d_offs >= H + KV

    # Write Q columns (fp8)
    q_mask = mask_t[:, None] & in_q[None, :]
    tl.store(Q_fp8_ptr + t_offs[:, None] * H + d_offs[None, :], vals_fp8, mask=q_mask)

    # Write K columns (fp8)
    k_d = d_offs - H
    k_mask = mask_t[:, None] & in_k[None, :]
    tl.store(K_fp8_ptr + t_offs[:, None] * KV + k_d[None, :], vals_fp8, mask=k_mask)

    # Write V columns (fp8)
    v_d = d_offs - H - KV
    v_mask = mask_t[:, None] & in_v[None, :]
    tl.store(V_fp8_ptr + t_offs[:, None] * KV + v_d[None, :], vals_fp8, mask=v_mask)


def split_qkv_cast_fp8(
    qkv: torch.Tensor,   # [T, H + 2*KV] bfloat16
    q_size: int,          # H = num_q_heads * head_dim
    kv_size: int,         # KV = num_kv_heads * head_dim
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split fused qkv into q/k/v and cast all to float8_e4m3fn in one pass.

    Replaces 6 separate kernel launches (3×.contiguous + k.to(fp8) + v.to(fp8)
    + q.to(fp8) inside FA3) with a single Triton kernel.  CUDA-graph-compatible.

    Returns:
        (q_fp8 [T, q_size], k_fp8 [T, kv_size], v_fp8 [T, kv_size]) — fp8.
    """
    T_val = qkv.shape[0]
    W = q_size + 2 * kv_size
    assert qkv.shape[1] == W, f"qkv width {qkv.shape[1]} != q_size+2*kv_size={W}"

    q_fp8 = torch.empty(T_val, q_size,  dtype=torch.float8_e4m3fn, device=qkv.device)
    k_fp8 = torch.empty(T_val, kv_size, dtype=torch.float8_e4m3fn, device=qkv.device)
    v_fp8 = torch.empty(T_val, kv_size, dtype=torch.float8_e4m3fn, device=qkv.device)

    BLOCK_T = 4    # tiles of 4 tokens — balanced scheduling vs overhead
    BLOCK_D = 128  # one tile = 128 fp8 elements = 128 bytes (store-friendly)
    grid = (triton.cdiv(T_val, BLOCK_T), triton.cdiv(W, BLOCK_D))

    _split_qkv_cast_fp8_kernel[grid](
        qkv, q_fp8, k_fp8, v_fp8,
        W=W, H=q_size, KV=kv_size,
        T_actual=T_val,
        BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
    )
    return q_fp8, k_fp8, v_fp8


# ── 1d. qk_norm_rope_split_cast_fp8 ─────────────────────────────────────────
#
# iter59 DEAD-END: Fused per-head RMSNorm + split-half RoPE + split + fp8.
#
# NOT USED: benchmarked as 1.5-2× SLOWER than vllm_fqkr + split_qkv_cast_fp8.
# Root cause: grid=(T, H_TOTAL=48) = 1.08M programs at T=22528, each handling
# only HALF_DIM=64 elements (~384 bytes). Too many tiny programs → 10% HBM BW
# vs ~80% for the separate CUDA+Triton kernels.
# vllm_fqkr CUDA kernel achieves 86% HBM BW — can't be beaten at this granularity.
#
# Current prefill flow (iter58, when _use_split_fp8=True):
#   1. _vllm_fused_qk_norm_rope(qkv, ...)   — in-place on [T,6144] bf16:
#        reads  T×6144×2 bytes  +  writes T×6144×2 bytes
#   2. split_qkv_cast_fp8(qkv, ...)         — reads [T,6144] bf16, writes fp8:
#        reads  T×6144×2 bytes  +  writes T×(4096+1024+1024)×1 bytes
#   Total HBM: 3×read + 2×write of [T,6144] bf16  ≈ T×37,888 bytes
#
# This kernel reads qkv [T,6144] bf16 ONCE and writes fp8 directly:
#   Total HBM: 1×read of [T,6144] bf16  +  1×write of [T,6144] fp8
#             ≈ T×18,432 bytes — but scheduling overhead dominates, not HBM.
#
# Grid: (T, H_TOTAL=48)  — one program per (token, head).
#   pid_h  0 .. H_Q_HEADS-1                  → Q heads: RMSNorm + RoPE + fp8
#   pid_h  H_Q_HEADS .. H_Q_HEADS+H_KV-1     → K heads: RMSNorm + RoPE + fp8
#   pid_h  H_Q_HEADS+H_KV .. H_TOTAL-1       → V heads: fp8 cast only
#
# RoPE style: split-half (neox, is_neox=True) for Qwen3
#   out[i]          = x[i]*cos[i] - x[i+HALF_DIM]*sin[i]
#   out[i+HALF_DIM] = x[i]*sin[i] + x[i+HALF_DIM]*cos[i]
# rope_cos_sin: [max_seq_len, HEAD_DIM] bf16, first HALF_DIM=cos, second=sin.

@triton.jit
def _qk_norm_rope_split_cast_fp8_kernel(
    QKV_ptr,        # [T, W] bfloat16, W = q_size + 2*kv_size = 6144
    Q_fp8_ptr,      # [T, q_size] float8_e4m3fn output
    K_fp8_ptr,      # [T, kv_size] float8_e4m3fn output
    V_fp8_ptr,      # [T, kv_size] float8_e4m3fn output
    Q_NORM_W_ptr,   # [HEAD_DIM] bfloat16 — per-head RMSNorm weight for Q
    K_NORM_W_ptr,   # [HEAD_DIM] bfloat16 — per-head RMSNorm weight for K
    ROPE_CS_ptr,    # [max_seq_len, HEAD_DIM] bf16: [:HALF_DIM]=cos, [HALF_DIM:]=sin
    POS_ptr,        # [T] int64 — rope position of each token
    T_actual,       # actual number of tokens (guard against grid rounding)
    eps,            # RMSNorm epsilon (float32)
    W:          tl.constexpr,   # = q_size + 2*kv_size = 6144
    H_Q:        tl.constexpr,   # = q_size  = 4096
    H_KV:       tl.constexpr,   # = kv_size = 1024
    H_Q_HEADS:  tl.constexpr,   # = num_q_heads  = 32
    H_KV_HEADS: tl.constexpr,   # = num_kv_heads = 8
    HEAD_DIM:   tl.constexpr,   # = 128
    HALF_DIM:   tl.constexpr,   # = 64
    ROPE_CS_STRIDE: tl.constexpr,  # = HEAD_DIM = 128 (row stride of rope table)
):
    """Each program processes one (token, head) tile of 128 fp8 elements.

    Q/K heads: load bf16, apply per-head RMSNorm, apply adjacent-pair RoPE,
               cast to fp8 and store.
    V heads:   load bf16, cast to fp8 and store (no norm/rope).
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)  # 0..H_TOTAL-1

    if pid_t >= T_actual:
        return

    half_offs = tl.arange(0, HALF_DIM)  # [0..63]

    # ── Q head: RMSNorm + RoPE + fp8 ─────────────────────────────────────────
    if pid_h < H_Q_HEADS:
        col_base = pid_h * HEAD_DIM
        row_base = pid_t * W + col_base
        x_first  = tl.load(QKV_ptr + row_base + half_offs            ).to(tl.float32)
        x_second = tl.load(QKV_ptr + row_base + HALF_DIM + half_offs ).to(tl.float32)

        # Per-head RMSNorm: use all 128 elements for the variance estimate
        ss   = tl.sum(x_first * x_first + x_second * x_second)
        rstd = tl.rsqrt(ss * (1.0 / HEAD_DIM) + eps)
        x_first  = x_first  * rstd
        x_second = x_second * rstd
        nw_first  = tl.load(Q_NORM_W_ptr + half_offs            ).to(tl.float32)
        nw_second = tl.load(Q_NORM_W_ptr + HALF_DIM + half_offs ).to(tl.float32)
        x_first   = x_first  * nw_first
        x_second  = x_second * nw_second

        # Split-half (neox) RoPE
        pos     = tl.load(POS_ptr + pid_t).to(tl.int32)
        cs_base = pos * ROPE_CS_STRIDE
        cos_val = tl.load(ROPE_CS_ptr + cs_base +            half_offs).to(tl.float32)
        sin_val = tl.load(ROPE_CS_ptr + cs_base + HALF_DIM + half_offs).to(tl.float32)
        out_first  = x_first * cos_val - x_second * sin_val
        out_second = x_first * sin_val + x_second * cos_val

        out_base = pid_t * H_Q + pid_h * HEAD_DIM
        tl.store(Q_fp8_ptr + out_base + half_offs,            out_first.to(tl.float8e4nv))
        tl.store(Q_fp8_ptr + out_base + HALF_DIM + half_offs, out_second.to(tl.float8e4nv))
        return

    # ── K head: RMSNorm + RoPE + fp8 ─────────────────────────────────────────
    if pid_h < H_Q_HEADS + H_KV_HEADS:
        k_head   = pid_h - H_Q_HEADS
        col_base = H_Q + k_head * HEAD_DIM
        row_base = pid_t * W + col_base
        x_first  = tl.load(QKV_ptr + row_base + half_offs            ).to(tl.float32)
        x_second = tl.load(QKV_ptr + row_base + HALF_DIM + half_offs ).to(tl.float32)

        ss   = tl.sum(x_first * x_first + x_second * x_second)
        rstd = tl.rsqrt(ss * (1.0 / HEAD_DIM) + eps)
        x_first  = x_first  * rstd
        x_second = x_second * rstd
        nw_first  = tl.load(K_NORM_W_ptr + half_offs            ).to(tl.float32)
        nw_second = tl.load(K_NORM_W_ptr + HALF_DIM + half_offs ).to(tl.float32)
        x_first   = x_first  * nw_first
        x_second  = x_second * nw_second

        pos     = tl.load(POS_ptr + pid_t).to(tl.int32)
        cs_base = pos * ROPE_CS_STRIDE
        cos_val = tl.load(ROPE_CS_ptr + cs_base +            half_offs).to(tl.float32)
        sin_val = tl.load(ROPE_CS_ptr + cs_base + HALF_DIM + half_offs).to(tl.float32)
        out_first  = x_first * cos_val - x_second * sin_val
        out_second = x_first * sin_val + x_second * cos_val

        out_base = pid_t * H_KV + k_head * HEAD_DIM
        tl.store(K_fp8_ptr + out_base + half_offs,            out_first.to(tl.float8e4nv))
        tl.store(K_fp8_ptr + out_base + HALF_DIM + half_offs, out_second.to(tl.float8e4nv))
        return

    # ── V head: fp8 cast only (no norm or rope) ───────────────────────────────
    v_head   = pid_h - H_Q_HEADS - H_KV_HEADS
    col_base = H_Q + H_KV + v_head * HEAD_DIM
    row_base = pid_t * W + col_base
    # V has no rotation — read all HEAD_DIM elements contiguously
    full_offs = tl.arange(0, HEAD_DIM)
    x_vals = tl.load(QKV_ptr + row_base + full_offs).to(tl.float32)

    out_base = pid_t * H_KV + v_head * HEAD_DIM
    tl.store(V_fp8_ptr + out_base + full_offs, x_vals.to(tl.float8e4nv))


def qk_norm_rope_split_cast_fp8(
    qkv: torch.Tensor,           # [T, W=6144] bfloat16
    q_norm_w: torch.Tensor,      # [HEAD_DIM=128] bfloat16
    k_norm_w: torch.Tensor,      # [HEAD_DIM=128] bfloat16
    rope_cos_sin: torch.Tensor,  # [max_seq_len, HEAD_DIM=128] bfloat16
    positions: torch.Tensor,     # [T] int64
    q_size: int,                 # = num_q_heads * head_dim = 4096
    kv_size: int,                # = num_kv_heads * head_dim = 1024
    eps: float,                  # RMSNorm epsilon
    num_q_heads: int,            # 32
    num_kv_heads: int,           # 8
    head_dim: int,               # 128
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused per-head RMSNorm + split-half (neox) RoPE + qkv split + fp8 cast.

    Replaces _vllm_fused_qk_norm_rope (in-place bf16) followed by
    split_qkv_cast_fp8 (read bf16 → write fp8) with a single kernel that
    reads qkv once and writes fp8 directly — saving ~2× [T, 6144] bf16
    of HBM traffic per layer.

    Returns:
        (q_fp8 [T, q_size], k_fp8 [T, kv_size], v_fp8 [T, kv_size]) — fp8.
    """
    T   = qkv.shape[0]
    W   = q_size + 2 * kv_size
    assert qkv.shape[1] == W, f"qkv width {qkv.shape[1]} != {W}"

    q_fp8 = torch.empty(T, q_size,  dtype=torch.float8_e4m3fn, device=qkv.device)
    k_fp8 = torch.empty(T, kv_size, dtype=torch.float8_e4m3fn, device=qkv.device)
    v_fp8 = torch.empty(T, kv_size, dtype=torch.float8_e4m3fn, device=qkv.device)

    H_TOTAL = num_q_heads + 2 * num_kv_heads   # = 48

    _qk_norm_rope_split_cast_fp8_kernel[(T, H_TOTAL)](
        qkv, q_fp8, k_fp8, v_fp8,
        q_norm_w, k_norm_w, rope_cos_sin, positions,
        T_actual=T,
        eps=eps,
        W=W,
        H_Q=q_size,
        H_KV=kv_size,
        H_Q_HEADS=num_q_heads,
        H_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        ROPE_CS_STRIDE=head_dim,
        num_warps=2,
    )
    return q_fp8, k_fp8, v_fp8


# ── 1e. qk_norm_rope_split_cast_fp8 + write KV to cache (fused) ─────────────
#
# iter111: Fuse write_kv_to_blocks into qk_norm_rope_split_cast_fp8 for decode.
# Instead of writing K/V to intermediate tensors and then scattering to KV cache
# in a second kernel, K/V heads write directly to the paged KV cache.
# Saves 36 kernel launches per decode step (~180-360 µs at ~5-10 µs/launch).
# For decode, tok2seq = arange(B) so seq_idx = token_idx = pid_t.

@triton.jit
def _qk_norm_rope_split_fp8_write_kv_kernel(
    QKV_ptr,        # [T, W] bfloat16, W = q_size + 2*kv_size
    Q_fp8_ptr,      # [T, q_size] float8_e4m3fn output (Q only)
    Q_NORM_W_ptr,   # [HEAD_DIM] bfloat16
    K_NORM_W_ptr,   # [HEAD_DIM] bfloat16
    ROPE_CS_ptr,    # [max_seq_len, HEAD_DIM] bf16
    POS_ptr,        # [T] int64
    KeyCache_ptr,   # [total_blocks, block_size, H_kv, head_dim] fp8
    ValCache_ptr,   # same
    BlockTables_ptr, # [num_seqs, max_blocks_per_seq] int32
    T_actual,
    eps,
    max_blocks_per_seq,
    block_size,
    W:          tl.constexpr,
    H_Q:        tl.constexpr,
    H_KV:       tl.constexpr,
    H_Q_HEADS:  tl.constexpr,
    H_KV_HEADS: tl.constexpr,
    HEAD_DIM:   tl.constexpr,
    HALF_DIM:   tl.constexpr,
    ROPE_CS_STRIDE: tl.constexpr,
):
    """Fused QK norm + RoPE + split + fp8 cast + KV cache write for decode.

    Same grid as _qk_norm_rope_split_cast_fp8_kernel: (T, H_TOTAL).
    Q heads: write to Q_fp8_ptr as before.
    K/V heads: write directly to paged KV cache (skip intermediate tensors).
    For decode: seq_idx = pid_t (tok2seq = arange).
    """
    pid_t = tl.program_id(0)
    pid_h = tl.program_id(1)

    if pid_t >= T_actual:
        return

    half_offs = tl.arange(0, HALF_DIM)

    # ── Q head: RMSNorm + RoPE + fp8 → Q output ─────────────────────────
    if pid_h < H_Q_HEADS:
        col_base = pid_h * HEAD_DIM
        row_base = pid_t * W + col_base
        x_first  = tl.load(QKV_ptr + row_base + half_offs            ).to(tl.float32)
        x_second = tl.load(QKV_ptr + row_base + HALF_DIM + half_offs ).to(tl.float32)

        ss   = tl.sum(x_first * x_first + x_second * x_second)
        rstd = tl.rsqrt(ss * (1.0 / HEAD_DIM) + eps)
        x_first  = x_first  * rstd
        x_second = x_second * rstd
        nw_first  = tl.load(Q_NORM_W_ptr + half_offs            ).to(tl.float32)
        nw_second = tl.load(Q_NORM_W_ptr + HALF_DIM + half_offs ).to(tl.float32)
        x_first   = x_first  * nw_first
        x_second  = x_second * nw_second

        pos     = tl.load(POS_ptr + pid_t).to(tl.int32)
        cs_base = pos * ROPE_CS_STRIDE
        cos_val = tl.load(ROPE_CS_ptr + cs_base +            half_offs).to(tl.float32)
        sin_val = tl.load(ROPE_CS_ptr + cs_base + HALF_DIM + half_offs).to(tl.float32)
        out_first  = x_first * cos_val - x_second * sin_val
        out_second = x_first * sin_val + x_second * cos_val

        out_base = pid_t * H_Q + pid_h * HEAD_DIM
        tl.store(Q_fp8_ptr + out_base + half_offs,            out_first.to(tl.float8e4nv))
        tl.store(Q_fp8_ptr + out_base + HALF_DIM + half_offs, out_second.to(tl.float8e4nv))
        return

    # ── K head: RMSNorm + RoPE + fp8 → KV cache ─────────────────────────
    if pid_h < H_Q_HEADS + H_KV_HEADS:
        k_head   = pid_h - H_Q_HEADS
        col_base = H_Q + k_head * HEAD_DIM
        row_base = pid_t * W + col_base
        x_first  = tl.load(QKV_ptr + row_base + half_offs            ).to(tl.float32)
        x_second = tl.load(QKV_ptr + row_base + HALF_DIM + half_offs ).to(tl.float32)

        ss   = tl.sum(x_first * x_first + x_second * x_second)
        rstd = tl.rsqrt(ss * (1.0 / HEAD_DIM) + eps)
        x_first  = x_first  * rstd
        x_second = x_second * rstd
        nw_first  = tl.load(K_NORM_W_ptr + half_offs            ).to(tl.float32)
        nw_second = tl.load(K_NORM_W_ptr + HALF_DIM + half_offs ).to(tl.float32)
        x_first   = x_first  * nw_first
        x_second  = x_second * nw_second

        pos     = tl.load(POS_ptr + pid_t).to(tl.int32)
        cs_base = pos * ROPE_CS_STRIDE
        cos_val = tl.load(ROPE_CS_ptr + cs_base +            half_offs).to(tl.float32)
        sin_val = tl.load(ROPE_CS_ptr + cs_base + HALF_DIM + half_offs).to(tl.float32)
        out_first  = x_first * cos_val - x_second * sin_val
        out_second = x_first * sin_val + x_second * cos_val

        # Write directly to KV cache: KeyCache[block_id, slot, k_head, :]
        # For decode: seq_idx = pid_t (tok2seq = arange)
        block_in_seq  = pos // block_size
        slot_in_block = pos % block_size
        block_id = tl.load(BlockTables_ptr + pid_t * max_blocks_per_seq + block_in_seq)
        # NHD layout: [total_blocks, block_size, H_kv, head_dim]
        dst_base = block_id * (block_size * H_KV_HEADS * HEAD_DIM) \
                   + slot_in_block * (H_KV_HEADS * HEAD_DIM) \
                   + k_head * HEAD_DIM
        tl.store(KeyCache_ptr + dst_base + half_offs,            out_first.to(tl.float8e4nv))
        tl.store(KeyCache_ptr + dst_base + HALF_DIM + half_offs, out_second.to(tl.float8e4nv))
        return

    # ── V head: fp8 cast → KV cache ─────────────────────────────────────
    v_head   = pid_h - H_Q_HEADS - H_KV_HEADS
    col_base = H_Q + H_KV + v_head * HEAD_DIM
    row_base = pid_t * W + col_base
    # V has no rotation — read all HEAD_DIM elements contiguously
    full_offs = tl.arange(0, HEAD_DIM)
    x_vals = tl.load(QKV_ptr + row_base + full_offs).to(tl.float32)

    # Write directly to KV cache: ValCache[block_id, slot, v_head, :]
    pos = tl.load(POS_ptr + pid_t).to(tl.int32)
    block_in_seq  = pos // block_size
    slot_in_block = pos % block_size
    block_id = tl.load(BlockTables_ptr + pid_t * max_blocks_per_seq + block_in_seq)
    dst_base = block_id * (block_size * H_KV_HEADS * HEAD_DIM) \
               + slot_in_block * (H_KV_HEADS * HEAD_DIM) \
               + v_head * HEAD_DIM
    tl.store(ValCache_ptr + dst_base + full_offs, x_vals.to(tl.float8e4nv))


def qk_norm_rope_split_cast_fp8_write_kv(
    qkv: torch.Tensor,           # [T, W=6144] bfloat16
    q_norm_w: torch.Tensor,      # [HEAD_DIM=128] bfloat16
    k_norm_w: torch.Tensor,      # [HEAD_DIM=128] bfloat16
    rope_cos_sin: torch.Tensor,  # [max_seq_len, HEAD_DIM=128] bfloat16
    positions: torch.Tensor,     # [T] int64
    q_size: int,
    kv_size: int,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    key_cache: torch.Tensor,     # [total_blocks, block_size, H_kv, head_dim] fp8
    val_cache: torch.Tensor,     # same
    block_tables: torch.Tensor,  # [num_seqs, max_blocks_per_seq] int32
    block_size: int,
) -> torch.Tensor:               # q_fp8 [T, q_size]
    """Fused QK norm + RoPE + split + fp8 cast + KV cache write for decode.

    Returns only Q (fp8).  K/V are written directly to the paged KV cache,
    eliminating the separate write_kv_to_blocks kernel launch.
    """
    T   = qkv.shape[0]
    W   = q_size + 2 * kv_size
    q_fp8 = torch.empty(T, q_size, dtype=torch.float8_e4m3fn, device=qkv.device)

    H_TOTAL = num_q_heads + 2 * num_kv_heads
    _, max_blocks_per_seq = block_tables.shape

    _qk_norm_rope_split_fp8_write_kv_kernel[(T, H_TOTAL)](
        qkv, q_fp8,
        q_norm_w, k_norm_w, rope_cos_sin, positions,
        key_cache, val_cache,
        block_tables,
        T_actual=T,
        eps=eps,
        max_blocks_per_seq=max_blocks_per_seq,
        block_size=block_size,
        W=W,
        H_Q=q_size,
        H_KV=kv_size,
        H_Q_HEADS=num_q_heads,
        H_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        HALF_DIM=head_dim // 2,
        ROPE_CS_STRIDE=head_dim,
        num_warps=2,
    )
    return q_fp8


# ── 2. flash_attn_varlen_prefill ─────────────────────────────────────────────

@triton.jit
def _flash_attn_varlen_prefill_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    CuSeqlens_ptr,    # [num_seqs + 1] cumulative sequence lengths
    scale,
    max_seqlen,
    H,                # number of Q heads
    head_dim: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """FlashAttention-2 for batched variable-length prefill (causal).

    Grid: (num_seqs, H, ceil(max_seqlen / BLOCK_Q))
    Q/K/V layout: [total_tokens, H, head_dim]
    """
    seq_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    q_tile_idx = tl.program_id(2)

    # Sequence boundaries
    seq_start = tl.load(CuSeqlens_ptr + seq_idx)
    seq_end = tl.load(CuSeqlens_ptr + seq_idx + 1)
    seqlen = seq_end - seq_start

    # Q tile range
    q_start = q_tile_idx * BLOCK_Q
    if q_start >= seqlen:
        return

    d_offsets = tl.arange(0, head_dim)
    q_offsets = q_start + tl.arange(0, BLOCK_Q)  # [BLOCK_Q]
    q_mask = q_offsets < seqlen

    # Load Q tile: [BLOCK_Q, head_dim]
    # Q_ptr layout: [total_tokens, H, head_dim]
    # Token index = seq_start + q_offsets
    token_q = seq_start + q_offsets  # [BLOCK_Q]
    q_ptrs = Q_ptr + token_q[:, None] * H * head_dim + head_idx * head_dim + d_offsets[None, :]
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)  # [BLOCK_Q, D]

    # Online softmax accumulators
    acc = tl.zeros([BLOCK_Q, head_dim], dtype=tl.float32)
    m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)

    # Causal: each query at position q_pos can attend to k_pos in [0, q_pos]
    # q_pos = q_start + i (within sequence)
    # kv_limit for the whole tile = q_start + BLOCK_Q (positions up to last query in tile)
    # We apply per-element masking within the tile
    kv_limit = tl.minimum(q_start + BLOCK_Q, seqlen)

    for kv_start in range(0, kv_limit, BLOCK_K):
        kv_offsets = kv_start + tl.arange(0, BLOCK_K)  # [BLOCK_K]
        kv_mask = kv_offsets < seqlen

        # Load K tile: [BLOCK_K, D]
        token_k = seq_start + kv_offsets
        k_ptrs = K_ptr + token_k[:, None] * H * head_dim + head_idx * head_dim + d_offsets[None, :]
        k = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        # Scores: [BLOCK_Q, BLOCK_K]
        scores = tl.dot(q, tl.trans(k)) * scale

        # Causal mask: query i can only attend to kv j if (seq_start + q_offsets[i]) >= (seq_start + kv_offsets[j])
        # i.e. q_offsets[i] >= kv_offsets[j]
        causal_mask = q_offsets[:, None] >= kv_offsets[None, :]  # [BLOCK_Q, BLOCK_K]
        valid_mask = q_mask[:, None] & kv_mask[None, :] & causal_mask
        scores = tl.where(valid_mask, scores, float("-inf"))

        # Online softmax update
        m_new = tl.maximum(m_i, tl.max(scores, axis=1))  # [BLOCK_Q]
        correction = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new[:, None])  # [BLOCK_Q, BLOCK_K]

        # Load V tile: [BLOCK_K, D]
        v_ptrs = V_ptr + token_k[:, None] * H * head_dim + head_idx * head_dim + d_offsets[None, :]
        v = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        # Update accumulator
        acc = acc * correction[:, None] + tl.dot(exp_scores, v)
        l_i = l_i * correction + tl.sum(exp_scores, axis=1)
        m_i = m_new

    # Normalize
    out = acc / tl.maximum(l_i[:, None], 1e-6)

    # Store output: [BLOCK_Q, head_dim] → Out[token_q, head_idx, :]
    out_ptrs = Out_ptr + token_q[:, None] * H * head_dim + head_idx * head_dim + d_offsets[None, :]
    _sample = tl.load(Q_ptr + seq_start * H * head_dim + head_idx * head_dim)
    tl.store(out_ptrs, out.to(_sample.dtype), mask=q_mask[:, None])


def flash_attn_varlen_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    max_seqlen: int,
    scale: float | None = None,
    BLOCK_Q: int = 64,
    BLOCK_K: int = 64,
) -> torch.Tensor:
    """FlashAttention-2 for batched variable-length prefill (causal).

    Args:
        q: [total_tokens, H_q, head_dim]
        k: [total_tokens, H_q, head_dim]  (already expanded for GQA before calling)
        v: [total_tokens, H_q, head_dim]
        cu_seqlens: [num_seqs + 1] int32 cumulative sequence lengths
        max_seqlen: max sequence length in this batch

    Returns:
        out: [total_tokens, H_q, head_dim]
    """
    total_tokens, H, D = q.shape
    num_seqs = cu_seqlens.shape[0] - 1

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    out = torch.empty_like(q)

    num_q_tiles = triton.cdiv(max_seqlen, BLOCK_Q)
    grid = (num_seqs, H, num_q_tiles)

    _flash_attn_varlen_prefill_kernel[grid](
        q.contiguous(), k.contiguous(), v.contiguous(), out,
        cu_seqlens.to(torch.int32),
        scale=scale,
        max_seqlen=max_seqlen,
        H=H,
        head_dim=D,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
    )

    return out


# ── 3. paged_flash_attn_decode ───────────────────────────────────────────────

@triton.jit
def _paged_flash_attn_decode_kernel(
    Q_ptr,            # [B_decode, H_q, head_dim]
    KeyCache_ptr,     # [total_blocks, H_kv, block_size, head_dim]
    ValCache_ptr,     # [total_blocks, H_kv, block_size, head_dim]
    Out_ptr,          # [B_decode, H_q, head_dim]
    BlockTables_ptr,  # [B_decode, max_blocks_per_seq] int32
    ContextLens_ptr,  # [B_decode] int32
    scale,
    H_q, H_kv, kv_group_size,
    max_blocks_per_seq,
    block_size: tl.constexpr,
    head_dim: tl.constexpr,
):
    """Paged flash decode attention (S_q = 1 per sequence).

    Grid: (B_decode * H_q,)
    Each program: one (seq, q_head) pair reads all cached KV blocks.
    GQA: h_kv = h_q // kv_group_size
    """
    pid = tl.program_id(0)
    b = pid // H_q
    h_q = pid % H_q
    h_kv = h_q // kv_group_size

    context_len = tl.load(ContextLens_ptr + b)

    d_offsets = tl.arange(0, head_dim)

    # Load Q[b, h_q, :] — single query
    q_base = b * H_q * head_dim + h_q * head_dim
    q = tl.load(Q_ptr + q_base + d_offsets).to(tl.float32)

    # Flash decode: online softmax accumulation over paged blocks
    acc = tl.zeros([head_dim], dtype=tl.float32)
    m_i = float("-inf")
    l_i = 0.0

    n_blocks = (context_len + block_size - 1) // block_size

    for block_in_seq in range(0, n_blocks):
        # Look up physical block ID
        bt_ptr = BlockTables_ptr + b * max_blocks_per_seq + block_in_seq
        block_id = tl.load(bt_ptr)

        # KV base: KeyCache[block_id, h_kv, :, :]
        kv_head_stride = block_size * head_dim
        kv_block_stride = H_kv * kv_head_stride
        kv_base = block_id * kv_block_stride + h_kv * kv_head_stride

        # How many slots in this block are valid?
        slots_in_block = tl.minimum(block_size, context_len - block_in_seq * block_size)

        slot_offsets = tl.arange(0, block_size)
        slot_mask = slot_offsets < slots_in_block

        # Load K block: [block_size, head_dim]
        k_ptrs = KeyCache_ptr + kv_base + slot_offsets[:, None] * head_dim + d_offsets[None, :]
        k = tl.load(k_ptrs, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        # Scores: [block_size]
        scores = tl.sum(q[None, :] * k, axis=1) * scale
        scores = tl.where(slot_mask, scores, float("-inf"))

        # Online softmax update
        block_max = tl.max(scores, axis=0)
        m_new = tl.maximum(m_i, block_max)
        correction = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new)

        # Load V block: [block_size, head_dim]
        v_ptrs = ValCache_ptr + kv_base + slot_offsets[:, None] * head_dim + d_offsets[None, :]
        v = tl.load(v_ptrs, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        acc = acc * correction + tl.sum(exp_scores[:, None] * v, axis=0)
        l_i = l_i * correction + tl.sum(exp_scores)
        m_i = m_new

    # Normalize and store
    out = acc / tl.maximum(l_i, 1e-6)
    out_base = b * H_q * head_dim + h_q * head_dim
    _sample = tl.load(Q_ptr + q_base)
    tl.store(Out_ptr + out_base + d_offsets, out.to(_sample.dtype))


def paged_flash_attn_decode(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    val_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    kv_group_size: int,
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """Paged flash decode attention for a batch of single-step decode sequences.

    Args:
        q: [B_decode, H_q, head_dim]
        key_cache: [total_blocks, H_kv, block_size, head_dim]
        val_cache: same
        block_tables: [B_decode, max_blocks_per_seq] int32
        context_lens: [B_decode] int32 — valid KV length for each sequence
        kv_group_size: H_q // H_kv
        block_size: tokens per block

    Returns:
        out: [B_decode, H_q, head_dim]
    """
    B, H_q, D = q.shape
    total_blocks, H_kv, _bs, _ = key_cache.shape
    max_blocks_per_seq = block_tables.shape[1]

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    out = torch.empty_like(q)

    _paged_flash_attn_decode_kernel[(B * H_q,)](
        q.contiguous(),
        key_cache.contiguous(),
        val_cache.contiguous(),
        out,
        block_tables.to(torch.int32),
        context_lens.to(torch.int32),
        scale=scale,
        H_q=H_q,
        H_kv=H_kv,
        kv_group_size=kv_group_size,
        max_blocks_per_seq=max_blocks_per_seq,
        block_size=block_size,
        head_dim=D,
    )

    return out


# ── 3b. paged_flash_attn_decode_splitk ───────────────────────────────────────
# Split-K variant of paged decode attention.
#
# The standard kernel launches B×H_q programs that each loop over all n_blocks
# sequentially → few programs per SM → low occupancy and poor memory pipelining.
#
# Split-K decomposes each (seq, head) into split_k independent partial reductions
# over disjoint block ranges.  Grid becomes B×H_q×split_k (4096 at typical
# B=32, H_q=32, split_k=4) → ~31 programs per SM on H100 (132 SMs).
#
# Two-pass algorithm:
#   Pass 1 — _paged_flash_attn_decode_splitk_kernel:
#     Each (b, h, s) program runs online softmax over blocks
#     [s*stride, (s+1)*stride).  Writes partial (acc, m, l) to scratch.
#   Pass 2 — _paged_flash_attn_decode_reduce_kernel:
#     Each (b, h) program merges split_k partial results using the
#     standard flash-attention log-sum-exp merge recurrence.

@triton.jit
def _paged_flash_attn_decode_splitk_kernel(
    Q_ptr,
    KeyCache_ptr,
    ValCache_ptr,
    PartialAcc_ptr,   # [B, H_q, split_k, head_dim]  fp32 accumulator
    PartialM_ptr,     # [B, H_q, split_k]             running max
    PartialL_ptr,     # [B, H_q, split_k]             running normaliser
    BlockTables_ptr,  # [B, max_blocks_per_seq] int32
    ContextLens_ptr,  # [B] int32
    scale,
    H_q, H_kv, kv_group_size,
    max_blocks_per_seq,
    split_k,          # total number of splits (runtime)
    block_size: tl.constexpr,
    head_dim:   tl.constexpr,
):
    """Pass 1: partial online-softmax reduction over a block range."""
    pid   = tl.program_id(0)
    # Decode over (b, h_q, split_idx) — flat grid
    split_idx = pid % split_k
    bh        = pid // split_k
    b         = bh // H_q
    h_q       = bh %  H_q
    h_kv      = h_q // kv_group_size

    context_len = tl.load(ContextLens_ptr + b)
    n_blocks    = (context_len + block_size - 1) // block_size

    # Block range for this split
    blocks_per_split = (n_blocks + split_k - 1) // split_k
    blk_start = split_idx * blocks_per_split
    blk_end   = tl.minimum(blk_start + blocks_per_split, n_blocks)

    d_offsets = tl.arange(0, head_dim)

    # Load Q
    q_base = b * H_q * head_dim + h_q * head_dim
    q = tl.load(Q_ptr + q_base + d_offsets).to(tl.float32)

    acc = tl.zeros([head_dim], dtype=tl.float32)
    m_i = float("-inf")
    l_i = 0.0

    kv_head_stride  = block_size * head_dim
    kv_block_stride = H_kv * kv_head_stride

    for block_in_seq in range(blk_start, blk_end):
        bt_ptr   = BlockTables_ptr + b * max_blocks_per_seq + block_in_seq
        block_id = tl.load(bt_ptr)
        kv_base  = block_id * kv_block_stride + h_kv * kv_head_stride

        slots_in_block = tl.minimum(block_size, context_len - block_in_seq * block_size)
        slot_offsets   = tl.arange(0, block_size)
        slot_mask      = slot_offsets < slots_in_block

        k_ptrs = KeyCache_ptr + kv_base + slot_offsets[:, None] * head_dim + d_offsets[None, :]
        k      = tl.load(k_ptrs, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        scores     = tl.sum(q[None, :] * k, axis=1) * scale
        scores     = tl.where(slot_mask, scores, float("-inf"))
        block_max  = tl.max(scores, axis=0)
        m_new      = tl.maximum(m_i, block_max)
        correction = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new)

        v_ptrs = ValCache_ptr + kv_base + slot_offsets[:, None] * head_dim + d_offsets[None, :]
        v      = tl.load(v_ptrs, mask=slot_mask[:, None], other=0.0).to(tl.float32)

        acc = acc * correction + tl.sum(exp_scores[:, None] * v, axis=0)
        l_i = l_i * correction + tl.sum(exp_scores)
        m_i = m_new

    # Write partial result: [B, H_q, split_k, head_dim] / [B, H_q, split_k]
    out_base  = (b * H_q * split_k + h_q * split_k + split_idx)
    tl.store(PartialM_ptr + out_base, m_i)
    tl.store(PartialL_ptr + out_base, l_i)
    acc_base  = out_base * head_dim
    _q_sample = tl.load(Q_ptr + q_base)
    # Store acc in fp32 (partial reductions need full precision)
    tl.store(PartialAcc_ptr + acc_base + d_offsets, acc)


@triton.jit
def _paged_flash_attn_decode_reduce_kernel(
    PartialAcc_ptr,  # [B, H_q, split_k, head_dim]  fp32
    PartialM_ptr,    # [B, H_q, split_k]             fp32
    PartialL_ptr,    # [B, H_q, split_k]             fp32
    Out_ptr,         # [B, H_q, head_dim]
    Q_ptr,           # used for dtype sample only
    split_k,
    H_q,
    head_dim: tl.constexpr,
):
    """Pass 2: merge split_k partial softmax states into the final output."""
    pid = tl.program_id(0)
    b   = pid // H_q
    h_q = pid %  H_q

    d_offsets = tl.arange(0, head_dim)

    # Iteratively merge: start with split 0, fold in 1..split_k-1
    base0      = (b * H_q * split_k + h_q * split_k) * head_dim
    acc        = tl.load(PartialAcc_ptr + base0 + d_offsets)
    m_global   = tl.load(PartialM_ptr + b * H_q * split_k + h_q * split_k)
    l_global   = tl.load(PartialL_ptr + b * H_q * split_k + h_q * split_k)

    for s in range(1, split_k):
        base_s    = (b * H_q * split_k + h_q * split_k + s) * head_dim
        acc_s     = tl.load(PartialAcc_ptr + base_s + d_offsets)
        m_s       = tl.load(PartialM_ptr + b * H_q * split_k + h_q * split_k + s)
        l_s       = tl.load(PartialL_ptr + b * H_q * split_k + h_q * split_k + s)

        m_new     = tl.maximum(m_global, m_s)
        c_global  = tl.exp(m_global - m_new)
        c_s       = tl.exp(m_s - m_new)

        acc      = acc * c_global + acc_s * c_s
        l_global = l_global * c_global + l_s * c_s
        m_global = m_new

    out = acc / tl.maximum(l_global, 1e-6)

    out_base  = (b * H_q + h_q) * head_dim
    _q_sample = tl.load(Q_ptr + b * H_q * head_dim + h_q * head_dim)
    tl.store(Out_ptr + out_base + d_offsets, out.to(_q_sample.dtype))


def paged_flash_attn_decode_splitk(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    val_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    kv_group_size: int,
    block_size: int,
    scale: float | None = None,
    split_k: int = 4,
) -> torch.Tensor:
    """Split-K paged flash decode attention.

    Same interface as paged_flash_attn_decode, but launches B×H_q×split_k
    programs instead of B×H_q.  This improves SM occupancy from ~8 to ~31
    per SM on H100 at B=32, H_q=32, split_k=4.

    Args:
        q:             [B, H_q, head_dim]
        key_cache:     [total_blocks, H_kv, block_size, head_dim]
        val_cache:     same
        block_tables:  [B, max_blocks_per_seq] int32
        context_lens:  [B] int32
        kv_group_size: H_q // H_kv
        block_size:    tokens per physical block
        split_k:       number of parallel block-range splits per (seq, head)

    Returns:
        out: [B, H_q, head_dim]
    """
    B, H_q, D    = q.shape
    H_kv         = key_cache.shape[1]
    max_blocks   = block_tables.shape[1]

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    # Partial result buffers (fp32 for numerical precision)
    partial_acc = torch.empty(B, H_q, split_k, D,  dtype=torch.float32, device=q.device)
    partial_m   = torch.full( (B, H_q, split_k),   float("-inf"), dtype=torch.float32, device=q.device)
    partial_l   = torch.zeros(B, H_q, split_k,                   dtype=torch.float32, device=q.device)

    # Pass 1: split-k partial reductions
    _paged_flash_attn_decode_splitk_kernel[(B * H_q * split_k,)](
        q.contiguous(),
        key_cache.contiguous(),
        val_cache.contiguous(),
        partial_acc, partial_m, partial_l,
        block_tables.to(torch.int32),
        context_lens.to(torch.int32),
        scale=scale,
        H_q=H_q, H_kv=H_kv, kv_group_size=kv_group_size,
        max_blocks_per_seq=max_blocks,
        split_k=split_k,
        block_size=block_size,
        head_dim=D,
    )

    # Pass 2: merge partial results
    out = torch.empty_like(q)
    _paged_flash_attn_decode_reduce_kernel[(B * H_q,)](
        partial_acc, partial_m, partial_l, out,
        q.contiguous(),
        split_k=split_k,
        H_q=H_q,
        head_dim=D,
    )

    return out


# ── 3d. paged_flash_attn_decode_fi  (FlashInfer backend) ─────────────────────
# Production-grade paged decode attention using FlashInfer 0.5+.
# Achieves ~80% HBM bandwidth utilisation vs ~38% for the baseline Triton kernel,
# closing most of the gap to vLLM.
#
# Interface identical to paged_flash_attn_decode / paged_flash_attn_decode_splitk.
# The wrapper handles the CSR block-table format expected by FlashInfer.
# Pass a pre-initialised `wrapper` (BatchDecodeWithPagedKVCacheWrapper) to avoid
# re-allocating the 128 MB workspace on every call.

def build_flashinfer_wrapper(device: str = "cuda") -> "object | None":
    """Create a reusable FlashInfer decode wrapper (call once at load time, eager mode)."""
    if not _FLASHINFER_AVAILABLE:
        return None
    workspace = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    return _fi.BatchDecodeWithPagedKVCacheWrapper(
        workspace, kv_layout="NHD", use_tensor_cores=True
    )


def build_flashinfer_cg_wrapper(
    batch_size: int,
    max_blocks_per_seq: int,
    device: str = "cuda",
) -> "tuple | None":
    """Create a CUDA-graph-compatible FlashInfer wrapper with pre-allocated static buffers.

    Returns (wrapper, s_indptr, s_indices, s_last_page) or None if FlashInfer unavailable.
    The caller must update the static buffers with .copy_() before each plan() + graph.replay().
    """
    if not _FLASHINFER_AVAILABLE:
        return None

    workspace  = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    s_indptr   = torch.zeros(batch_size + 1, dtype=torch.int32, device=device)
    s_indices  = torch.zeros(batch_size * max_blocks_per_seq, dtype=torch.int32, device=device)
    s_last_pg  = torch.ones(batch_size, dtype=torch.int32, device=device)

    wrapper = _fi.CUDAGraphBatchDecodeWithPagedKVCacheWrapper(
        workspace, s_indptr, s_indices, s_last_pg, kv_layout="NHD",
        use_tensor_cores=True
    )
    return wrapper, s_indptr, s_indices, s_last_pg


def _block_tables_to_csr(
    block_tables: torch.Tensor,   # [B, max_blocks] int32, padded with -1
    context_lens: torch.Tensor,   # [B] int32 — valid KV tokens AFTER current write
    block_size: int,
):
    """Convert our padded block_tables to FlashInfer's CSR (indptr/indices/last_page_len).

    Fully vectorized — no Python loops or GPU-CPU syncs.
    """
    B, max_blocks = block_tables.shape

    # [B] — blocks per sequence, [B] — valid tokens in last block
    n_blocks  = (context_lens + block_size - 1) // block_size
    last_page = context_lens - (n_blocks - 1) * block_size

    # indptr: [B+1] cumulative block count
    indptr = torch.zeros(B + 1, dtype=torch.int32, device=block_tables.device)
    torch.cumsum(n_blocks, dim=0, out=indptr[1:])

    # indices: flatten valid block IDs — use boolean mask (no Python loop, no .item())
    col_idx  = torch.arange(max_blocks, dtype=torch.int32, device=block_tables.device)
    valid    = col_idx.unsqueeze(0) < n_blocks.unsqueeze(1)   # [B, max_blocks] bool
    indices  = block_tables[valid]                             # [total_valid_blocks] int32

    return indptr, indices, last_page.to(torch.int32)


def plan_flashinfer_decode(
    wrapper,
    block_tables: torch.Tensor,   # [B, max_blocks] int32
    context_lens: torch.Tensor,   # [B] int32  (AFTER writing current token)
    kv_group_size: int,
    block_size: int,
    head_dim: int,
    H_q: int,
    H_kv: int,
    scale: float,
    dtype: torch.dtype,
    kv_dtype: "torch.dtype | None" = None,  # None → same as dtype
) -> bool:
    """Plan a FlashInfer decode step once.  Call before the layer loop.

    Returns True if planning succeeded, False if FlashInfer unavailable.
    The planned wrapper can then be passed to paged_flash_attn_decode_fi
    which only calls wrapper.run() (no re-plan per layer).
    """
    if not _FLASHINFER_AVAILABLE or wrapper is None:
        return False

    indptr, indices, last_page = _block_tables_to_csr(block_tables, context_lens, block_size)
    wrapper.plan(
        indptr, indices, last_page,
        num_qo_heads=H_q,
        num_kv_heads=H_kv,
        head_dim=head_dim,
        page_size=block_size,
        sm_scale=scale,
        q_data_type=dtype,
        kv_data_type=kv_dtype if kv_dtype is not None else dtype,
    )
    return True


def paged_flash_attn_decode_fi(
    q: torch.Tensor,              # [B, H_q, head_dim]
    key_cache: torch.Tensor,      # [total_blocks, H_kv, block_size, head_dim]  (layer slice)
    val_cache: torch.Tensor,      # same
    block_tables: torch.Tensor,   # [B, max_blocks] int32  (unused — plan was called already)
    context_lens: torch.Tensor,   # [B] int32  (unused — plan was called already)
    kv_group_size: int,
    block_size: int,
    scale: float | None = None,
    wrapper=None,                 # ALREADY PLANNED BatchDecodeWithPagedKVCacheWrapper
) -> torch.Tensor:
    """FlashInfer-backed paged flash decode.

    IMPORTANT: wrapper must have been planned already by plan_flashinfer_decode().
    Call plan_flashinfer_decode() once per decode step BEFORE the layer loop,
    then call this function once per layer (run-only, no re-plan).

    Falls back to split-K if wrapper is None or FlashInfer unavailable.
    """
    if not _FLASHINFER_AVAILABLE or wrapper is None:
        return paged_flash_attn_decode_splitk(
            q, key_cache, val_cache, block_tables, context_lens,
            kv_group_size, block_size, scale,
        )
    # Pass K and V as a tuple — no copy/stack, no re-plan
    return wrapper.run(q, (key_cache, val_cache))


# ── 3e. FlashInfer paged prefill ──────────────────────────────────────────────
# Replaces gather_kv_from_blocks + torch.cat + flash_attn_chunked_prefill.
#
# Key insight: write_kv_to_blocks already wrote the current chunk to paged blocks
# BEFORE the attention call, so FlashInfer can read K/V directly from paged cache.
# This eliminates:
#   1. gather_kv_from_blocks — copies prior context from paged blocks to dense tensor
#   2. torch.cat([prior_k, chunk_k]) — creates a large intermediate tensor per layer
#   3. Our Triton flash_attn_chunked_prefill kernel
#
# For fresh prefill (ctx=0): paged KV contains only the current chunk.
# For continuation (ctx>0): paged KV contains prior context + current chunk.
# FlashInfer with causal=True handles both correctly.

def build_flashinfer_prefill_wrapper(device: str = "cuda"):
    """Create a BatchPrefillWithPagedKVCacheWrapper (eager mode, call once at load)."""
    if not _FLASHINFER_AVAILABLE:
        return None
    workspace = torch.empty(256 * 1024 * 1024, dtype=torch.uint8, device=device)
    return _fi.BatchPrefillWithPagedKVCacheWrapper(workspace, kv_layout="NHD")


def plan_flashinfer_prefill(
    wrapper,
    qo_indptr:          torch.Tensor,   # [n_prefill+1] int32 — cumul query lengths
    paged_kv_indptr:    torch.Tensor,   # [n_prefill+1] int32 — cumul KV block counts
    paged_kv_indices:   torch.Tensor,   # [total_kv_blocks] int32 — physical block IDs
    paged_kv_last_page: torch.Tensor,   # [n_prefill] int32 — valid tokens in last block
    H_q: int, H_kv: int, head_dim: int,
    block_size: int, scale: float, dtype: torch.dtype,
    kv_dtype: "torch.dtype | None" = None,  # None → same as dtype
) -> bool:
    """Plan FlashInfer paged prefill. Returns True on success.

    When kv_dtype is fp8, passes use_fp16_qk_reduction=True to force the
    non-SM90 kernel path.  FlashInfer's SM90 (Hopper WGMMA) fp8 prefill
    kernel has layout bugs in version 0.5.3; the fp16-QK-reduction fallback
    path compiles and runs correctly.
    """
    if not _FLASHINFER_AVAILABLE or wrapper is None:
        return False
    _kv = kv_dtype if kv_dtype is not None else dtype
    # use_fp16_qk_reduction=True selects the non-SM90 kernel (directory suffix
    # f16qk_True), avoiding the SM90 WGMMA fp8 layout bug in FlashInfer 0.5.3.
    use_fp16_qk = (_kv == torch.float8_e4m3fn)
    wrapper.plan(
        qo_indptr, paged_kv_indptr, paged_kv_indices, paged_kv_last_page,
        num_qo_heads=H_q, num_kv_heads=H_kv,
        head_dim_qk=head_dim, page_size=block_size,
        causal=True, sm_scale=scale,
        q_data_type=dtype,
        kv_data_type=_kv,
        use_fp16_qk_reduction=use_fp16_qk,
    )
    return True



# Pre-allocated descale cache for FA3 prefill: avoids 36 torch.ones() GPU
# allocations per prefill step (one per layer).  Keyed by (max_n, H_kv, device).
_fa3_prefill_descale_cache: dict[tuple, torch.Tensor] = {}


def fa3_paged_prefill_fp8(
    q:               torch.Tensor,   # [T_pf, H_q, head_dim] bfloat16
    key_cache:       torch.Tensor,   # [total_blocks, block_size, H_kv, head_dim] fp8 NHD
    val_cache:       torch.Tensor,   # same
    block_tables_pf: torch.Tensor,   # [n_prefill, max_blks_per_seq] int32
    cu_seqlens_q:    torch.Tensor,   # [n_prefill+1] int32 cumulative query lengths
    seqused_k:       torch.Tensor,   # [n_prefill] int32 total KV length per seq
    max_seqlen_q:    int,
    max_seqlen_k:    int,
    scale:           float,
) -> "torch.Tensor | None":
    """FA3 paged fp8 prefill — 3.35× faster than FlashInfer paged fp8 (HND).

    Requires NHD KV cache layout: [num_blocks, block_size, H_kv, head_dim].
    Q is cast to fp8 internally; descales are set to 1.0 (unscaled fp8 KV).
    Returns bfloat16 output [T_pf, H_q, head_dim], or None if FA3 unavailable.
    """
    if not _FA3_AVAILABLE or _fa3_varlen_func is None:
        return None
    n_pf = block_tables_pf.shape[0]
    H_kv = key_cache.shape[2]
    # iter58: skip cast when caller already provides fp8 q (split_qkv_cast_fp8 path)
    q_fp8 = q if q.dtype == torch.float8_e4m3fn else q.to(torch.float8_e4m3fn)
    # iter75: pre-allocate descale tensor (all ones) to avoid 36 GPU allocations
    # per prefill step. The tensor is cached by (max_n, H_kv, device) and sliced.
    _cache_key = (n_pf, H_kv, q.device)
    descale = _fa3_prefill_descale_cache.get(_cache_key)
    if descale is None:
        descale = torch.ones(n_pf, H_kv, dtype=torch.float32, device=q.device)
        _fa3_prefill_descale_cache[_cache_key] = descale
    return _fa3_varlen_func(
        q=q_fp8,
        k=key_cache,
        v=val_cache,
        max_seqlen_q=max_seqlen_q,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        block_table=block_tables_pf,
        causal=True,
        softmax_scale=scale,
        q_descale=descale,
        k_descale=descale,
        v_descale=descale,
        fa_version=3,
    )


def build_fa3_decode_meta_buf(
    batch_size: int,
    num_kv_heads: int,
    device: str = "cuda",
    max_seqlen_k: int = 10240,
    num_heads_q: int = 32,
    headdim: int = 128,
    block_size: int = 10240,
) -> "tuple | None":
    """Pre-allocate static tensors for FA3 paged decode in a CUDA graph.

    Returns a 6-tuple:
        (cu_seqlens_q, q_descale, k_descale, v_descale, sched_meta_buf, max_seqlen_k)
    or None if FA3 decode is unavailable.

    All tensors live on the GPU and are captured into the CUDA graph.
    iter128: sched_meta_buf is now pre-computed here (not before each replay).
    The FA3 scheduler metadata depends only on (B, max_seqlen_k, H_q, H_kv,
    headdim, page_size) — NOT on actual cache_seqlens.  Verified empirically:
    get_scheduler_metadata returns identical output for all seqused_k values
    at fixed B.  This eliminates ~0.014ms of host+GPU work per decode step.
    """
    if not _FA3_DECODE_AVAILABLE or _fa3_get_scheduler_meta is None:
        return None
    B, H_kv = batch_size, num_kv_heads
    # cu_seqlens_q = [0,1,...,B] — every decode seq contributes exactly 1 query token
    cu_seqlens_q   = torch.arange(B + 1, dtype=torch.int32, device=device)
    # Descales = 1.0 — simple fp8 cast with no explicit activation scale
    q_descale      = torch.ones(B, H_kv, dtype=torch.float32, device=device)
    k_descale      = torch.ones(B, H_kv, dtype=torch.float32, device=device)
    v_descale      = torch.ones(B, H_kv, dtype=torch.float32, device=device)
    # iter128: compute scheduler_metadata ONCE at build time.
    # iter129: num_splits=1 — with B=88, H_kv=4 we have 352 thread blocks on
    # 132 SMs (~2.67 waves).  Split-K (auto) adds a reduction step that isn't
    # needed at this occupancy level; forcing num_splits=1 eliminates it.
    _dummy_seqlens = torch.ones(B, dtype=torch.int32, device=device)
    sched_meta_buf = _fa3_get_scheduler_meta(
        batch_size=B,
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_kv_heads,
        headdim=headdim,
        cache_seqlens=_dummy_seqlens,
        qkv_dtype=torch.float8_e4m3fn,
        page_size=block_size,
        causal=False,
        num_splits=1,
    )
    return (cu_seqlens_q, q_descale, k_descale, v_descale, sched_meta_buf, max_seqlen_k)


def update_fa3_decode_meta(
    sched_meta_buf: torch.Tensor,  # [B+1] int32, pre-allocated, updated in-place
    seqused_k: torch.Tensor,       # [B] int32, actual KV lengths per sequence
    max_seqlen_k: int,             # Python int — frozen for CUDA graph
    num_heads_q: int,
    num_heads_kv: int,
    headdim: int,
    block_size: int,
) -> None:
    """Update FA3 scheduler metadata before graph replay.

    ~0.009ms vs ~0.247ms for FlashInfer plan() — 26× faster.
    Must be called before each self._graph.replay() when using FA3 decode.
    """
    if _fa3_get_scheduler_meta is None:
        return
    new_meta = _fa3_get_scheduler_meta(
        batch_size=seqused_k.shape[0],
        max_seqlen_q=1,
        max_seqlen_k=max_seqlen_k,
        num_heads_q=num_heads_q,
        num_heads_kv=num_heads_kv,
        headdim=headdim,
        cache_seqlens=seqused_k,
        qkv_dtype=torch.float8_e4m3fn,
        page_size=block_size,
        causal=False,  # iter60: single-token decode never needs causal masking
        num_splits=1,  # iter129: match build_fa3_decode_meta_buf
    )
    sched_meta_buf.copy_(new_meta)


def fa3_paged_decode_fp8(
    q:             torch.Tensor,   # [B, H_q, D] bfloat16
    key_cache:     torch.Tensor,   # [total_blocks, block_size, H_kv, D] fp8 NHD
    val_cache:     torch.Tensor,   # same
    block_tables:  torch.Tensor,   # [B, max_blocks] int32
    cu_seqlens_q:  torch.Tensor,   # [B+1] int32, = arange(B+1), static
    seqused_k:     torch.Tensor,   # [B] int32, actual KV lengths per seq
    q_descale:     torch.Tensor,   # [B, H_kv] float32, = ones, static
    k_descale:     torch.Tensor,   # [B, H_kv] float32, = ones, static
    v_descale:     torch.Tensor,   # [B, H_kv] float32, = ones, static
    sched_meta:    torch.Tensor,   # [B+1] int32, updated before graph replay
    scale:         float,
    max_seqlen_k:  int,            # Python int — frozen for CUDA graph
) -> "torch.Tensor | None":
    """FA3 paged fp8 decode attention.  CUDA-graph-compatible.

    CUDA graph requirements:
    - block_tables, seqused_k: static tensors updated via .copy_() before replay
    - sched_meta: updated via update_fa3_decode_meta() before replay
    - max_seqlen_k: frozen Python int (= max_model_len), never recomputed
    - cu_seqlens_q, *_descale: constants, never modified

    Returns bfloat16 [B, H_q, D], or None if FA3 unavailable.
    """
    if not _FA3_AVAILABLE or _fa3_varlen_func is None:
        return None
    # iter57: skip cast when caller already provides fp8 q (split_qkv_cast_fp8 path)
    q_fp8 = q if q.dtype == torch.float8_e4m3fn else q.to(torch.float8_e4m3fn)
    # iter129: num_splits=1 — matches build_fa3_decode_meta_buf.
    return _fa3_varlen_func(
        q=q_fp8,
        k=key_cache,
        v=val_cache,
        max_seqlen_q=1,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        block_table=block_tables,
        causal=False,  # iter60: max_seqlen_q=1 → causal mask never fires; non-causal path is faster
        softmax_scale=scale,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        fa_version=3,
        scheduler_metadata=sched_meta,
        num_splits=1,
    )


def _build_prefill_csr(
    block_tables:      torch.Tensor,   # [n_prefill, max_blocks] int32
    prefill_query_lens:   list[int],
    prefill_context_lens: list[int],
    block_size: int,
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build CSR tensors for FlashInfer paged prefill.

    Returns (qo_indptr, paged_kv_indptr, paged_kv_indices, last_page_len).
    """
    n = len(prefill_query_lens)
    total_lens  = [c + q for c, q in zip(prefill_context_lens, prefill_query_lens)]
    n_kv_blocks = [(t + block_size - 1) // block_size for t in total_lens]
    last_page   = [(t - 1) % block_size + 1 for t in total_lens]

    # qo_indptr
    cum_q = [0]
    for q in prefill_query_lens:
        cum_q.append(cum_q[-1] + q)
    qo_indptr = torch.tensor(cum_q, dtype=torch.int32, device=device)

    # paged_kv_indptr
    cum_kv = [0]
    for nb in n_kv_blocks:
        cum_kv.append(cum_kv[-1] + nb)
    kv_indptr = torch.tensor(cum_kv, dtype=torch.int32, device=device)

    # paged_kv_indices — vectorized if all seqs have same n_kv_blocks (common case)
    if len(set(n_kv_blocks)) == 1:
        nb = n_kv_blocks[0]
        indices = block_tables[:n, :nb].reshape(-1).to(torch.int32)
    else:
        max_nb = max(n_kv_blocks)
        col_idx = torch.arange(max_nb, dtype=torch.int32, device=device)
        nb_t    = torch.tensor(n_kv_blocks, dtype=torch.int32, device=device)
        valid   = col_idx.unsqueeze(0) < nb_t.unsqueeze(1)
        indices = block_tables[:n, :max_nb][valid].to(torch.int32)

    last_page_t = torch.tensor(last_page, dtype=torch.int32, device=device)
    return qo_indptr, kv_indptr, indices, last_page_t


# ── 4. flash_attn_chunked_prefill ────────────────────────────────────────────
# Used for continuation chunks in chunked prefill, where the query subsequence
# (current chunk) is shorter than the full KV subsequence (prior context + chunk).
# Q layout:   [total_query_tokens, H, D]   (only the new chunk tokens)
# K/V layout: [total_kv_tokens,    H, D]   (prior context + chunk tokens, concatenated)
# context_offsets[i] = ctx_len for sequence i  (= kv_len[i] - query_len[i])

@triton.jit
def _flash_attn_chunked_prefill_kernel(
    Q_ptr, K_ptr, V_ptr, Out_ptr,
    CuSeqlensQ_ptr,         # [n_seqs + 1] int32 — cumulative query token counts
    CuSeqlensKV_ptr,        # [n_seqs + 1] int32 — cumulative KV token counts (ctx + chunk)
    ContextOffsets_ptr,     # [n_seqs] int32 — ctx_len per seq (= kv_len - query_len)
    scale,
    H_q, H_kv, kv_group_size,  # GQA: H_q Q heads, H_kv KV heads, kv_group_size = H_q // H_kv
    head_dim: tl.constexpr,
    BLOCK_Q:  tl.constexpr,
    BLOCK_K:  tl.constexpr,
):
    """FlashAttention-2 for chunked prefill with GQA.

    Q layout:   [total_query_tokens, H_q,  head_dim]
    K/V layout: [total_kv_tokens,    H_kv, head_dim]  (prior context + current chunk)

    Grid: (n_seqs, H_q, ceil(max_query_len / BLOCK_Q))
    GQA: KV head h_kv = q_head // kv_group_size
    Causal: query at absolute pos (ctx_offset + q_local) attends to KV 0..ctx_offset+q_local
    """
    seq_idx  = tl.program_id(0)
    head_idx = tl.program_id(1)   # Q head index
    q_tile   = tl.program_id(2)
    h_kv     = head_idx // kv_group_size   # KV head for this Q head

    q_start  = tl.load(CuSeqlensQ_ptr  + seq_idx)
    q_end    = tl.load(CuSeqlensQ_ptr  + seq_idx + 1)
    kv_start = tl.load(CuSeqlensKV_ptr + seq_idx)
    kv_end   = tl.load(CuSeqlensKV_ptr + seq_idx + 1)
    query_len = q_end  - q_start
    kv_len    = kv_end - kv_start
    ctx_len   = tl.load(ContextOffsets_ptr + seq_idx)

    q_local_start = q_tile * BLOCK_Q
    if q_local_start >= query_len:
        return

    d_offsets = tl.arange(0, head_dim)
    q_local   = q_local_start + tl.arange(0, BLOCK_Q)
    q_mask    = q_local < query_len
    q_abs     = ctx_len + q_local  # absolute position in the full (prior+chunk) sequence

    # Load Q tile: Q layout [total_q, H_q, D]
    token_q = q_start + q_local
    q_ptrs  = Q_ptr + token_q[:, None] * H_q * head_dim + head_idx * head_dim + d_offsets[None, :]
    q_data  = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0).to(tl.float32)

    acc = tl.zeros([BLOCK_Q, head_dim], dtype=tl.float32)
    m_i = tl.full([BLOCK_Q], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)

    kv_limit = tl.minimum(ctx_len + q_local_start + BLOCK_Q, kv_len)

    for kv_start_local in range(0, kv_limit, BLOCK_K):
        kv_local = kv_start_local + tl.arange(0, BLOCK_K)
        kv_mask  = kv_local < kv_len

        # K/V layout [total_kv, H_kv, D] — use h_kv for GQA
        token_kv = kv_start + kv_local
        k_ptrs   = K_ptr + token_kv[:, None] * H_kv * head_dim + h_kv * head_dim + d_offsets[None, :]
        k_data   = tl.load(k_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        scores = tl.dot(q_data, tl.trans(k_data)) * scale
        causal_mask = q_abs[:, None] >= kv_local[None, :]
        valid_mask  = q_mask[:, None] & kv_mask[None, :] & causal_mask
        scores = tl.where(valid_mask, scores, float("-inf"))

        m_new      = tl.maximum(m_i, tl.max(scores, axis=1))
        correction = tl.exp(m_i - m_new)
        exp_scores = tl.exp(scores - m_new[:, None])

        v_ptrs = V_ptr + token_kv[:, None] * H_kv * head_dim + h_kv * head_dim + d_offsets[None, :]
        v_data = tl.load(v_ptrs, mask=kv_mask[:, None], other=0.0).to(tl.float32)

        acc = acc * correction[:, None] + tl.dot(exp_scores, v_data)
        l_i = l_i * correction + tl.sum(exp_scores, axis=1)
        m_i = m_new

    out = acc / tl.maximum(l_i[:, None], 1e-6)
    # Write Q-layout output [total_q, H_q, D]
    out_ptrs = Out_ptr + token_q[:, None] * H_q * head_dim + head_idx * head_dim + d_offsets[None, :]
    _sample  = tl.load(Q_ptr + q_start * H_q * head_dim + head_idx * head_dim)
    tl.store(out_ptrs, out.to(_sample.dtype), mask=q_mask[:, None])


def flash_attn_chunked_prefill(
    q: torch.Tensor,               # [total_query_tokens, H_q,  head_dim]
    k: torch.Tensor,               # [total_kv_tokens,    H_kv, head_dim]  (prior+chunk, NOT expanded)
    v: torch.Tensor,               # same
    cu_seqlens_q:    torch.Tensor, # [n_seqs + 1] int32
    cu_seqlens_kv:   torch.Tensor, # [n_seqs + 1] int32
    context_offsets: torch.Tensor, # [n_seqs] int32 — ctx_len per seq
    max_query_len: int,
    kv_group_size: int = 1,        # H_q // H_kv; 1 = no GQA (H_q == H_kv)
    scale: float | None = None,
    BLOCK_Q: int = 64,
    BLOCK_K: int = 64,
) -> torch.Tensor:
    """FlashAttention-2 for chunked prefill with GQA support.

    K/V have H_kv heads; Q has H_q = H_kv * kv_group_size heads.
    context_offsets[i] is the number of prior-cached tokens for sequence i
    (0 for first chunk, chunk_size for second chunk, etc.).

    Returns:
        out: [total_query_tokens, H_q, head_dim]
    """
    _, H_q, D = q.shape
    H_kv     = k.shape[1]
    n_seqs   = cu_seqlens_q.shape[0] - 1
    if scale is None:
        scale = 1.0 / (D ** 0.5)

    out = torch.empty_like(q)
    grid = (n_seqs, H_q, triton.cdiv(max_query_len, BLOCK_Q))

    _flash_attn_chunked_prefill_kernel[grid](
        q.contiguous(), k.contiguous(), v.contiguous(), out,
        cu_seqlens_q.to(torch.int32),
        cu_seqlens_kv.to(torch.int32),
        context_offsets.to(torch.int32),
        scale=scale,
        H_q=H_q,
        H_kv=H_kv,
        kv_group_size=kv_group_size,
        head_dim=D,
        BLOCK_Q=BLOCK_Q,
        BLOCK_K=BLOCK_K,
    )
    return out


# ── 3c. paged_flash_attn_decode_tma ──────────────────────────────────────────
# TMA double-buffered paged flash decode for H100 (sm_90a).
#
# Problem with the baseline kernel: each iteration of the KV-block loop issues
# a blocking load from HBM (tl.load).  The SM stalls for ~150-200ns waiting
# for each cache miss.  This limits HBM bandwidth utilisation to ~38%.
#
# Fix: use H100 TMA (Tensor Memory Accelerator) + mbarrier to issue the load
# for block i+1 asynchronously while computing attention for block i.
# This "double-buffering" hides the DRAM latency completely.
#
# Grid: (B * H_q,) — identical to the baseline kernel.
# SMEM: two ping-pong K buffers + two ping-pong V buffers.
# Barriers: two mbarriers, one per buffer slot.
#
# Expected bandwidth utilisation: 75-80% (vs 38% baseline).

if _GLUON_AVAILABLE:

    @gluon.jit
    def _paged_flash_attn_decode_tma_kernel(
        Q_ptr,              # [B*H_q, head_dim]  (pre-flattened by wrapper)
        Out_ptr,            # [B*H_q, head_dim]
        BlockTables_ptr,    # [B, max_blocks_per_seq]  int32
        ContextLens_ptr,    # [B]  int32
        desc_k,             # Gluon TensorDescriptor for key_cache layer slice
        desc_v,             # Gluon TensorDescriptor for val_cache layer slice
        scale,
        H_q, H_kv, kv_group_size,
        max_blocks_per_seq,
        block_size: gl.constexpr,
        head_dim:   gl.constexpr,
        SMEM_LAYOUT: gl.constexpr,   # NVMMASharedLayout passed as constexpr
    ):
        """TMA double-buffered paged decode. One program per (seq, q_head)."""
        pid  = gl.program_id(0)
        b    = pid // H_q
        h_q  = pid %  H_q
        h_kv = h_q // kv_group_size

        context_len = gl.load(ContextLens_ptr + b)
        n_blocks    = (context_len + block_size - 1) // block_size

        # ── Load Q [head_dim] into registers via AutoLayout ──────────────
        # AutoLayout required: expand_dims (q[None,:]) needs SliceLayout/AutoLayout.
        # gl.arange required: GluonSemantic.arange needs layout arg.
        d = gl.arange(0, head_dim)                           # [head_dim] AutoLayout
        q = gl.load(Q_ptr + pid * head_dim + d).to(tl.float32)

        # ── Allocate SMEM double buffers ─────────────────────────────────
        k_smem0 = gl.allocate_shared_memory(gl.float16, [block_size, head_dim], SMEM_LAYOUT)
        k_smem1 = gl.allocate_shared_memory(gl.float16, [block_size, head_dim], SMEM_LAYOUT)
        v_smem0 = gl.allocate_shared_memory(gl.float16, [block_size, head_dim], SMEM_LAYOUT)
        v_smem1 = gl.allocate_shared_memory(gl.float16, [block_size, head_dim], SMEM_LAYOUT)

        # ── Allocate mbarriers (one per buffer slot) ─────────────────────
        bar0 = gl.allocate_shared_memory(gl.int64, [1], _hmb.MBarrierLayout())
        bar1 = gl.allocate_shared_memory(gl.int64, [1], _hmb.MBarrierLayout())
        _hmb.init(bar0, count=0)   # TMA-only: no thread arrives needed
        _hmb.init(bar1, count=0)

        # nbytes for one K or V tile (fp16 = 2 bytes)
        nbytes: gl.constexpr = block_size * head_dim * 2

        # ── Pre-loop: issue TMA for block 0 → slot 0 ────────────────────
        blk0     = gl.load(BlockTables_ptr + b * max_blocks_per_seq)
        tma_row0 = blk0 * H_kv * block_size + h_kv * block_size
        _hmb.expect(bar0, nbytes)
        _htma.async_copy_global_to_shared(desc_k, [tma_row0, 0], bar0, k_smem0)
        _hmb.expect(bar0, nbytes)
        _htma.async_copy_global_to_shared(desc_v, [tma_row0, 0], bar0, v_smem0)

        # ── Online softmax state ──────────────────────────────────────────
        # Use gl.full with AutoLayout; tl.dot provides concrete layout for the
        # downstream solver (dot output gives a concrete layout → backpropagates
        # to acc and to the splat constants in gl.full calls).
        acc = gl.full([head_dim], 0.0, gl.float32)
        m_i = float("-inf")
        l_i = 0.0

        # ── Main loop ─────────────────────────────────────────────────────
        for i in range(n_blocks):
            cur   = i % 2
            nxt   = 1 - cur
            phase = i // 2

            # Prefetch next block before waiting (maximise overlap)
            has_next = i + 1 < n_blocks
            if has_next:
                blk_nxt     = gl.load(BlockTables_ptr + b * max_blocks_per_seq + i + 1)
                tma_row_nxt = blk_nxt * H_kv * block_size + h_kv * block_size
                if nxt == 0:
                    _hmb.expect(bar0, nbytes)
                    _htma.async_copy_global_to_shared(desc_k, [tma_row_nxt, 0], bar0, k_smem0)
                    _hmb.expect(bar0, nbytes)
                    _htma.async_copy_global_to_shared(desc_v, [tma_row_nxt, 0], bar0, v_smem0)
                else:
                    _hmb.expect(bar1, nbytes)
                    _htma.async_copy_global_to_shared(desc_k, [tma_row_nxt, 0], bar1, k_smem1)
                    _hmb.expect(bar1, nbytes)
                    _htma.async_copy_global_to_shared(desc_v, [tma_row_nxt, 0], bar1, v_smem1)

            # Wait for current buffer and load K, V from SRAM
            # Both branches produce same tensor shape/dtype → compiler merges at join.
            if cur == 0:
                _hmb.wait(bar0, phase, deps=(k_smem0, v_smem0))
                k_tile = k_smem0.load(AutoLayout()).to(tl.float32)
                v_tile = v_smem0.load(AutoLayout()).to(tl.float32)
            else:
                _hmb.wait(bar1, phase, deps=(k_smem1, v_smem1))
                k_tile = k_smem1.load(AutoLayout()).to(tl.float32)
                v_tile = v_smem1.load(AutoLayout()).to(tl.float32)

            # Attention compute — use tl.dot to avoid expand_dims restrictions.
            # tl.dot provides concrete DotOperandLayout constraints for the solver.
            # scores = Q @ K^T:  [1,D] × [D,BS] → [1,BS] → reshape → [BS]
            k_t     = tl.permute(k_tile, [1, 0])            # [head_dim, block_size]
            scores_2d = tl.dot(q.reshape(1, head_dim).to(tl.float32),
                                k_t.to(tl.float32))          # [1, block_size]
            scores  = scores_2d.reshape(block_size) * scale  # [block_size]

            # Mask padding slots in the last block
            slots_in_block = tl.minimum(block_size, context_len - i * block_size)
            slot_mask = gl.arange(0, block_size) < slots_in_block
            # gl.full avoids Python-scalar broadcast to auto_encoding tensors
            NEG_INF = gl.full([block_size], float("-inf"), gl.float32)
            scores  = tl.where(slot_mask, scores, NEG_INF)

            block_max  = tl.max(scores, axis=0)
            m_new      = tl.maximum(m_i, block_max)
            correction = tl.exp(m_i - m_new)
            exp_scores = tl.exp(scores - m_new)              # [block_size]

            # acc update = exp_scores @ V:  [1,BS] × [BS,D] → [1,D] → [D]
            acc_upd_2d = tl.dot(exp_scores.reshape(1, block_size).to(tl.float32),
                                 v_tile.to(tl.float32))      # [1, head_dim]
            acc = acc * correction + acc_upd_2d.reshape(head_dim)
            l_i = l_i * correction + tl.sum(exp_scores, axis=0)
            m_i = m_new

        # ── Epilogue ──────────────────────────────────────────────────────
        out = acc / tl.maximum(l_i, 1e-6)
        _s  = gl.load(Q_ptr + pid * head_dim)
        gl.store(Out_ptr + pid * head_dim + d, out.to(_s.dtype))

        # Release barriers and pin SMEM until stores complete
        _hmb.invalidate(bar0)
        _hmb.invalidate(bar1)
        k_smem0._keep_alive()
        k_smem1._keep_alive()
        v_smem0._keep_alive()
        v_smem1._keep_alive()


def paged_flash_attn_decode_tma(
    q: torch.Tensor,
    key_cache: torch.Tensor,
    val_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    kv_group_size: int,
    block_size: int,
    scale: float | None = None,
) -> torch.Tensor:
    """TMA double-buffered paged flash decode — H100 only.

    Drop-in replacement for paged_flash_attn_decode on sm_90a GPUs.
    Falls back to the split-K kernel on other GPUs or if Gluon is unavailable.

    Key_cache / val_cache are the LAYER slices: [total_blocks, H_kv, block_size, D].
    """
    B, H_q, D = q.shape
    H_kv      = key_cache.shape[1]
    max_blocks = block_tables.shape[1]

    if scale is None:
        scale = 1.0 / (D ** 0.5)

    # Fall back if Gluon not available or not on H100
    if not _GLUON_AVAILABLE or torch.cuda.get_device_capability()[0] < 9:
        return paged_flash_attn_decode_splitk(
            q, key_cache, val_cache, block_tables, context_lens,
            kv_group_size, block_size, scale,
        )

    total_blocks = key_cache.shape[0]
    kv_2d_k = key_cache.reshape(total_blocks * H_kv * block_size, D)
    kv_2d_v = val_cache.reshape(total_blocks * H_kv * block_size, D)

    # SMEM layout for [block_size, head_dim] tiles
    smem_layout = NVMMASharedLayout.get_default_for(
        block_shape=[block_size, D],
        dtype=tl.float16 if q.dtype == torch.float16 else tl.bfloat16,
    )

    desc_k = TensorDescriptor(
        base=kv_2d_k, shape=[total_blocks * H_kv * block_size, D],
        strides=[D, 1], block_shape=[block_size, D], layout=smem_layout,
    )
    desc_v = TensorDescriptor(
        base=kv_2d_v, shape=[total_blocks * H_kv * block_size, D],
        strides=[D, 1], block_shape=[block_size, D], layout=smem_layout,
    )

    # Flatten Q to [B*H_q, D] for simpler kernel addressing
    q_flat  = q.contiguous().reshape(B * H_q, D)
    out_flat = torch.empty_like(q_flat)

    _paged_flash_attn_decode_tma_kernel[(B * H_q,)](
        q_flat, out_flat,
        block_tables.to(torch.int32).contiguous(),
        context_lens.to(torch.int32).contiguous(),
        desc_k, desc_v,
        scale,
        H_q=H_q, H_kv=H_kv, kv_group_size=kv_group_size,
        max_blocks_per_seq=max_blocks,
        block_size=block_size,
        head_dim=D,
        SMEM_LAYOUT=smem_layout,
        num_warps=4,
        num_stages=1,
    )

    return out_flat.reshape(B, H_q, D)
