"""Block-wise FP8 weight GEMMs for Qwen3-8B-FP8.

Two-tier dispatch based on hardware support:
  - DeepGEMM E8M0 (H100/Blackwell, if available): highest throughput for decode
  - CUTLASS (H100 fallback / prefill slicing): broad compatibility

DeepGEMM path (decode — full fused weight tensors):
  1. Weights pre-processed once at load time via prepare_weights_for_deepgemm():
       - requant_weight_ue8m0_inplace: re-quantises to power-of-two (E8M0) scales
       - transform_sf_into_required_layout: TMA-aligned scale layout for DeepGEMM
  2. Activation quantization: column-major, use_ue8m0=True
  3. GEMM: torch.ops.vllm.fp8_gemm_nt_op

CUTLASS path (prefill — sliced weight tensors, or DeepGEMM unavailable):
  1. Activation quantization: column-major, use_ue8m0=False
  2. GEMM: torch.ops.vllm.padded_cutlass (pads M to multiple of 4)
  After prepare_weights_for_deepgemm(), weight+scale have E8M0 values but
  the scale is still shape [N//128, K//128] float32 — fully valid for CUTLASS.

Dequantize semantics:
  w_real[i,j] = w_fp8[i,j] * weight_scale_inv[i//128, j//128]

iter47: silu_mul_quant_fp8 now computes E8M0 scales (when _DG_E8M0=True) so
  the fused silu+quant kernel output can feed fp8_linear_preq_dg (DeepGEMM)
  instead of fp8_linear_preq (CUTLASS) for down_proj in the chunked prefill
  MLP path. At T//2=22528 DeepGEMM is ~20-30% faster than CUTLASS.

References:
  vLLM fp8_utils.py, input_quant_fp8.py, utils/deep_gemm.py
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    deepgemm_post_process_fp8_weight_block,
    per_token_group_quant_fp8 as _vllm_per_token_group_quant_fp8,
)
from vllm.utils.deep_gemm import (
    is_deep_gemm_e8m0_used,
    is_deep_gemm_supported,
)

# Determined once at import — both flags are cached functions.
_DG_SUPPORTED: bool = is_deep_gemm_supported()
_DG_E8M0: bool     = is_deep_gemm_e8m0_used()


def prepare_weights_for_deepgemm(
    w: torch.Tensor,
    w_scale_inv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Post-process fp8 weights for DeepGEMM. Call once at load time.

    Converts float32 block scales to E8M0 (power-of-two) format and transforms
    them to DeepGEMM's TMA-aligned internal layout.  The weight tensor is
    re-quantised in-place; the returned scale tensor is in DeepGEMM format.

    After this call w_scale_inv (the original tensor) holds E8M0 float32 values
    (shape unchanged: [N//128, K//128]) and can still be used by CUTLASS for
    prefill weight-slice GEMMs.

    Args:
        w:            [N, K] float8_e4m3fn — modified in-place to E8M0 quantisation
        w_scale_inv:  [N//128, K//128] float32 — modified in-place to E8M0 values

    Returns:
        (w, dg_scale): w unchanged (same tensor), dg_scale in DeepGEMM layout
    """
    return deepgemm_post_process_fp8_weight_block(
        wq=w, ws=w_scale_inv, quant_block_shape=(128, 128), use_e8m0=_DG_E8M0
    )


def per_token_group_quant_fp8(
    x: torch.Tensor,
    group_size: int = 128,
    eps: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token-group fp8 quantization with row-major scales (public API)."""
    return _vllm_per_token_group_quant_fp8(
        x, group_size=group_size, eps=eps, column_major_scales=False
    )


def fp8_linear(
    x: torch.Tensor,
    w: torch.Tensor,
    w_scale_inv: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
    _dg_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Block-wise FP8 linear layer.

    Uses DeepGEMM (E8M0) when _dg_scale is provided and DeepGEMM is available;
    falls back to CUTLASS otherwise.  DeepGEMM is used for decode (full fused
    weights); CUTLASS is used for prefill (sliced weights).

    Args:
        x:            Input activations [..., K], bfloat16, contiguous.
        w:            Weight matrix [N, K], float8_e4m3fn.
        w_scale_inv:  [N//128, K//128] float32 scales (CUTLASS path).
                      After prepare_weights_for_deepgemm() values are E8M0.
        out_dtype:    Output dtype (default bfloat16).
        _dg_scale:    DeepGEMM-formatted scale from prepare_weights_for_deepgemm().
                      If provided and _DG_SUPPORTED, uses the DeepGEMM path.

    Returns:
        Output tensor [..., N] in out_dtype.
    """
    x = x.contiguous()
    orig_shape = x.shape
    x_2d = x.reshape(-1, x.shape[-1])   # [M, K]
    M, K = x_2d.shape
    N = w.shape[0]

    # Empty-batch guard: CUTLASS and DeepGEMM both fail for M=0 (e.g., intermediate
    # prefill chunks where no sequence has completed its last chunk yet).
    if M == 0:
        return torch.empty((*orig_shape[:-1], N), dtype=out_dtype, device=x_2d.device)

    if _dg_scale is not None and _DG_SUPPORTED:
        # ── DeepGEMM path ────────────────────────────────────────────────────
        # Activation quantization: column-major, E8M0 power-of-two scales.
        x_fp8, x_scales = _vllm_per_token_group_quant_fp8(
            x_2d, group_size=128, column_major_scales=True, use_ue8m0=_DG_E8M0
        )
        output = torch.empty((M, N), dtype=out_dtype, device=x_2d.device)
        torch.ops.vllm.fp8_gemm_nt_op(
            x_fp8, x_scales, w, _dg_scale, output, _DG_E8M0
        )
    else:
        # ── CUTLASS path ─────────────────────────────────────────────────────
        # Activation quantization: column-major (required by CUTLASS on Hopper).
        x_fp8, x_scales = _vllm_per_token_group_quant_fp8(
            x_2d, group_size=128, column_major_scales=True
        )
        # padded_cutlass pads M to multiple of 4; internally calls
        # ops.cutlass_scaled_mm(x_fp8, w.T, scale_a=x_scales, scale_b=w_scale_inv.T)
        output = torch.ops.vllm.padded_cutlass(
            x_fp8, w, x_scales, w_scale_inv, [128, 128], out_dtype
        )

    return output.view(*orig_shape[:-1], N)


# ── Fused SiLU-Mul + FP8 Activation Quantization ──────────────────────────────
#
# iter46: At large prefill batch sizes (T=22528 per half-chunk), fusing
# silu(gate)*up with the per-token-group fp8 quantization saves one full
# [T, ff] bfloat16 HBM write+read per MLP layer (≈1.04 GB per layer per chunk).
# Over 2 chunks × 36 layers × 80 prefill steps this saves ~2.3s = ~1.1% speedup.
#
# ONLY used in forward_paged() chunked MLP path (T > 20000).
# NOT used in forward_decode_only() CUDA graph path (T=88 — overhead exceeds gain).

_FP8_E4M3_MAX: float = 448.0  # torch.finfo(torch.float8_e4m3fn).max


@triton.jit
def _silu_mul_quant_fp8_kernel(
    gate_up_ptr,    # [T, 2*ff] bfloat16; gate=[:, :ff], up=[:, ff:]
    fp8_out_ptr,    # [T, ff] float8_e4m3fn, row-major (output)
    scale_out_ptr,  # [ff//128, T] float32, column-major (output)
    T,              # number of tokens (runtime)
    ff,             # intermediate_size (runtime, = gate_up.shape[1] // 2)
    stride_gu_t,    # stride over token dim = 2*ff (runtime)
    FP8_MAX: tl.constexpr,   # = 448.0
    BLOCK_T: tl.constexpr,   # tokens per program = 128
    BLOCK_G: tl.constexpr,   # group size = 128 (must match quant group size)
    USE_E8M0: tl.constexpr,  # if True, round scale up to nearest power of 2 (E8M0)
):
    """One Triton program per (group, token-block): BLOCK_T tokens × BLOCK_G elements.

    Grid: (ff//BLOCK_G, cdiv(T, BLOCK_T))

    USE_E8M0=True: computes power-of-two (E8M0) activation scales required by
      DeepGEMM.  Formula: scale = 2^ceil(log2(absmax/fp8_max)).
    USE_E8M0=False: standard E4M3 scales, compatible with CUTLASS padded_cutlass.
    """
    pid_g = tl.program_id(0)   # which 128-element group within ff
    pid_t = tl.program_id(1)   # which 128-token block

    g_start = pid_g * BLOCK_G
    t_start = pid_t * BLOCK_T

    t_off = t_start + tl.arange(0, BLOCK_T)   # [BLOCK_T]
    g_off = g_start + tl.arange(0, BLOCK_G)   # [BLOCK_G]
    t_mask = t_off < T

    # Load gate[:, g_start:g_start+BLOCK_G]: rows from gate_up[:, :ff]
    gate = tl.load(
        gate_up_ptr + t_off[:, None] * stride_gu_t + g_off[None, :],
        mask=t_mask[:, None], other=0.0,
    ).to(tl.float32)

    # Load up[:, g_start:g_start+BLOCK_G]: rows from gate_up[:, ff:]
    up = tl.load(
        gate_up_ptr + t_off[:, None] * stride_gu_t + (ff + g_off[None, :]),
        mask=t_mask[:, None], other=0.0,
    ).to(tl.float32)

    # silu(gate) * up
    act = gate * tl.sigmoid(gate) * up  # [BLOCK_T, BLOCK_G]

    # Per-token scale: absmax of this 128-element group / fp8_max
    abs_max = tl.max(tl.abs(act), axis=1)   # [BLOCK_T]
    abs_max = tl.maximum(abs_max, 1e-12)
    scale_raw = abs_max / FP8_MAX           # [BLOCK_T]
    if USE_E8M0:
        # E8M0: round up to nearest power of 2 (required by DeepGEMM)
        # Formula from vLLM fp8_utils.py: 2^ceil(log2(scale_raw))
        scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
    else:
        scale = scale_raw

    # Quantize to fp8 (tl.float8e4nv = float8_e4m3fn on NVIDIA H100)
    act_fp8 = tl.clamp(act / scale[:, None], -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    # Store fp8 output: row-major [T, ff]
    tl.store(
        fp8_out_ptr + t_off[:, None] * ff + g_off[None, :],
        act_fp8,
        mask=t_mask[:, None],
    )

    # Store scale: column-major [ff//128, T], layout = scale[pid_g, token]
    tl.store(
        scale_out_ptr + pid_g * T + t_off,
        scale.to(tl.float32),
        mask=t_mask,
    )


# ── iter60: decode-path silu_mul_quant kernel (1 program per token per group) ──
#
# _silu_mul_quant_fp8_kernel above uses grid=(NUM_GROUPS, cdiv(T, BLOCK_T=128)).
# At decode batch size T=88 this gives only 96 programs (0.73 SM waves) →
# catastrophic memory-latency exposure at 4.5% SM occupancy → kernel is ~10×
# slower than the theoretical bandwidth limit.
#
# This kernel uses grid=(NUM_GROUPS, T): one program per (group, token).
# At T=88, ff=12288: grid=(96, 88) = 8448 programs × 128 threads → same high
# occupancy as _vllm_per_token_group_quant_fp8, with silu_mul fused in.
# Eliminates the intermediate silu_out [T, ff] bf16 write+read between
# silu_mul_fused and the internal quant in fp8_linear → saves ~3.5 µs/layer
# of CUDA graph kernel serialization + ~0.22 µs/layer of L2 bandwidth.
# Total: ~3.72 µs × 36 × 5120 ≈ 685 ms ≈ 0.35% of 197.6s.
#
# Used in forward_decode_only() CUDA graph path (T = cuda_graph_batch_size = 88).

@triton.jit
def _silu_mul_quant_fp8_by_token_kernel(
    gate_up_ptr,    # [T, 2*ff] bfloat16; gate=[:, :ff], up=[:, ff:]
    fp8_out_ptr,    # [T, ff] float8_e4m3fn, row-major (output)
    scale_out_ptr,  # [NUM_GROUPS, T] float32, column-major (output)
    T,              # number of tokens (runtime)
    ff,             # intermediate_size (runtime, = gate_up.shape[1] // 2)
    stride_gu_t,    # stride over token dim = 2*ff (runtime)
    FP8_MAX: tl.constexpr,   # = 448.0
    BLOCK_G: tl.constexpr,   # group size = 128 (must match quant group size)
    USE_E8M0: tl.constexpr,  # if True, round scale up to nearest power of 2 (E8M0)
):
    """One program per (group, token). Grid=(NUM_GROUPS, T).

    High occupancy at small T: at T=88, ff=12288 → 8448 programs.
    Each program handles exactly 1 token × BLOCK_G=128 elements.
    No wasted computation (no T-masking needed).

    USE_E8M0=True: computes E8M0 (power-of-two) scales for DeepGEMM.
    """
    pid_g = tl.program_id(0)   # group index [0, NUM_GROUPS)
    pid_t = tl.program_id(1)   # token index [0, T)

    g_off = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)

    # Load gate[pid_t, g_start:g_start+BLOCK_G] and up[pid_t, ff+g_start:ff+g_start+BLOCK_G]
    base = pid_t * stride_gu_t + g_off
    gate = tl.load(gate_up_ptr + base).to(tl.float32)
    up   = tl.load(gate_up_ptr + base + ff).to(tl.float32)

    # silu(gate) * up
    act = gate * tl.sigmoid(gate) * up  # [BLOCK_G]

    # Per-group E8M0/E4M3 scale: absmax over this 128-element group
    abs_max = tl.maximum(tl.max(tl.abs(act), axis=0), 1e-12)
    scale_raw = abs_max / FP8_MAX
    if USE_E8M0:
        scale = tl.math.exp2(tl.ceil(tl.log2(scale_raw)))
    else:
        scale = scale_raw

    # Quantize to fp8
    act_fp8 = tl.clamp(act / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    # Store fp8: row-major [T, ff], offset = pid_t * ff + g_off
    tl.store(fp8_out_ptr + pid_t * ff + g_off, act_fp8)
    # Store scale: column-major [NUM_GROUPS, T], offset = pid_g * T + pid_t
    tl.store(scale_out_ptr + pid_g * T + pid_t, scale.to(tl.float32))


def silu_mul_quant_fp8_decode(
    gate_up: torch.Tensor,
    use_e8m0: bool = _DG_E8M0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused silu(gate)*up → fp8 + column-major scales. Optimised for small T.

    Uses grid=(NUM_GROUPS, T): one program per (group, token).
    At T=88, ff=12288: 8448 programs → high SM occupancy, memory-latency hiding.

    Semantically identical to silu_mul_quant_fp8() but with a different grid
    that avoids the low-occupancy pathology of the BLOCK_T=128 kernel at T<128.

    Args:
        gate_up:  [T, 2*ff] bfloat16, contiguous.
        use_e8m0: If True, E8M0 (power-of-two) scales for DeepGEMM.

    Returns:
        fp8_out: [T, ff] float8_e4m3fn, row-major.
        scales:  [T, ff//128] float32, column-major strides (1, T).
    """
    assert gate_up.is_contiguous(), "gate_up must be contiguous"
    T, ff2 = gate_up.shape
    ff = ff2 // 2
    assert ff % 128 == 0, f"ff={ff} must be divisible by 128"
    NUM_GROUPS = ff // 128

    fp8_out = torch.empty(T, ff, dtype=torch.float8_e4m3fn, device=gate_up.device)
    scales_storage = torch.empty(NUM_GROUPS, T, dtype=torch.float32, device=gate_up.device)

    _silu_mul_quant_fp8_by_token_kernel[(NUM_GROUPS, T)](
        gate_up, fp8_out, scales_storage,
        T, ff,
        gate_up.stride(0),  # stride_gu_t = 2*ff
        FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_G=128,
        USE_E8M0=use_e8m0,
    )
    # .T is a view: shape [T, ff//128], strides (1, T) — column-major, matches DeepGEMM
    return fp8_out, scales_storage.T


# ── iter109: decode-path per-token fp8 E8M0 quantization (no silu_mul) ────────
#
# The O-proj GEMM in forward_decode_only uses fp8_linear(), which internally
# calls _vllm_per_token_group_quant_fp8 (a vLLM CUDA kernel) before the DeepGEMM.
# At T=88, this CUDA kernel takes ~9 µs/layer × 36 layers = 0.33 ms/step.
#
# This Triton kernel replaces the vLLM CUDA quantization with a decode-optimised
# grid=(K//128, T) kernel (same pattern as _silu_mul_quant_fp8_by_token_kernel
# but without the silu_mul computation).  Allows switching O-proj from fp8_linear
# (quant + GEMM) to per_token_quant_fp8_e8m0_decode + fp8_linear_preq_dg.

@triton.jit
def _per_token_quant_fp8_e8m0_kernel(
    x_ptr,          # [T, K] bfloat16, row-major (input)
    fp8_out_ptr,    # [T, K] float8_e4m3fn, row-major (output)
    scale_out_ptr,  # [NUM_GROUPS, T] float32, column-major (output)
    T,              # number of tokens (runtime)
    K,              # feature dimension (runtime)
    stride_x_t,     # stride over token dim = K (runtime)
    FP8_MAX: tl.constexpr,   # = 448.0
    BLOCK_G: tl.constexpr,   # group size = 128
):
    """Per-token-group fp8 E8M0 quantisation. Grid=(K//BLOCK_G, T).

    At T=88, K=4096: grid=(32, 88) = 2816 programs.
    Each program quantises one 128-element group for one token.
    """
    pid_g = tl.program_id(0)   # group index [0, K//BLOCK_G)
    pid_t = tl.program_id(1)   # token index [0, T)

    g_off = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)

    # Load x[pid_t, g_start:g_start+BLOCK_G]
    vals = tl.load(x_ptr + pid_t * stride_x_t + g_off).to(tl.float32)

    # Per-group E8M0 scale: absmax → power-of-two
    abs_max = tl.maximum(tl.max(tl.abs(vals), axis=0), 1e-12)
    scale = tl.math.exp2(tl.ceil(tl.log2(abs_max / FP8_MAX)))

    # Quantize to fp8
    fp8_vals = tl.clamp(vals / scale, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    # Store fp8: row-major [T, K]
    tl.store(fp8_out_ptr + pid_t * K + g_off, fp8_vals)
    # Store scale: column-major [NUM_GROUPS, T]
    tl.store(scale_out_ptr + pid_g * T + pid_t, scale.to(tl.float32))


def per_token_quant_fp8_e8m0_decode(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-token-group fp8 E8M0 quantisation optimised for decode batch size.

    Replaces vLLM's _vllm_per_token_group_quant_fp8 CUDA kernel in the O-proj
    decode path with a Triton kernel using grid=(K//128, T) for high occupancy
    at small T.

    Args:
        x: [T, K] bfloat16, contiguous.

    Returns:
        fp8_out: [T, K] float8_e4m3fn, row-major.
        scales:  [T, K//128] float32, column-major strides (1, T).
    """
    assert x.is_contiguous(), "x must be contiguous"
    T, K = x.shape
    assert K % 128 == 0, f"K={K} must be divisible by 128"
    NUM_GROUPS = K // 128

    fp8_out = torch.empty(T, K, dtype=torch.float8_e4m3fn, device=x.device)
    scales_storage = torch.empty(NUM_GROUPS, T, dtype=torch.float32, device=x.device)

    _per_token_quant_fp8_e8m0_kernel[(NUM_GROUPS, T)](
        x, fp8_out, scales_storage,
        T, K,
        x.stride(0),
        FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_G=128,
    )
    return fp8_out, scales_storage.T


def silu_mul_quant_fp8(
    gate_up: torch.Tensor,
    use_e8m0: bool = _DG_E8M0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused silu(gate)*up → fp8 output + column-major activation scales.

    Replaces the two-pass ``silu_mul_fused(gate_up)`` followed by
    ``per_token_group_quant_fp8(silu_out)`` inside ``fp8_linear``.
    Saves one [T, ff] bfloat16 HBM write+read per call.

    Only beneficial for large T (T ≥ ~1000). Use only in forward_paged()
    chunked MLP path.  NOT for the CUDA-graph decode path (T=88).

    Args:
        gate_up:  [T, 2*ff] bfloat16, contiguous.
                  gate = gate_up[:, :ff], up = gate_up[:, ff:]
        use_e8m0: If True, compute E8M0 (power-of-two) scales for DeepGEMM.
                  If False, compute E4M3 scales for CUTLASS (padded_cutlass).
                  Defaults to _DG_E8M0 (True on H100/Blackwell with DeepGEMM).

    Returns:
        fp8_out: [T, ff] float8_e4m3fn, row-major.
        scales:  [T, ff//128] float32, column-major strides (1, T).
                 E8M0 (power-of-two) when use_e8m0=True → fp8_linear_preq_dg.
                 E4M3 when use_e8m0=False → fp8_linear_preq (padded_cutlass).
    """
    assert gate_up.is_contiguous(), "gate_up must be contiguous"
    T, ff2 = gate_up.shape
    ff = ff2 // 2
    assert ff % 128 == 0, f"ff={ff} must be divisible by 128"

    fp8_out = torch.empty(T, ff, dtype=torch.float8_e4m3fn, device=gate_up.device)
    # Physical layout: [ff//128, T] so kernel stores scale[group, token] at group*T+token.
    # We return .T (a view with shape [T, ff//128], strides (1, T)) to match the format
    # expected by padded_cutlass / fp8_gemm_nt_op — same as vllm column_major_scales=True.
    scales_storage = torch.empty(ff // 128, T, dtype=torch.float32, device=gate_up.device)

    BLOCK_T = 128
    BLOCK_G = 128
    grid = (ff // BLOCK_G, triton.cdiv(T, BLOCK_T))

    _silu_mul_quant_fp8_kernel[grid](
        gate_up, fp8_out, scales_storage,
        T, ff,
        gate_up.stride(0),  # stride over T dim = 2*ff
        FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_T=BLOCK_T,
        BLOCK_G=BLOCK_G,
        USE_E8M0=use_e8m0,
    )
    # .T is a view: shape [T, ff//128], strides (1, T) — column-major
    return fp8_out, scales_storage.T


def fp8_linear_preq(
    x_fp8:     torch.Tensor,       # [M, K] float8_e4m3fn — pre-quantized
    x_scales:  torch.Tensor,       # [M, K//128] float32, column-major E4M3 scales
    w:         torch.Tensor,       # [N, K] float8_e4m3fn
    w_scale_inv: torch.Tensor,     # [N//128, K//128] float32
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FP8 GEMM with pre-quantized activations, CUTLASS backend.

    Fallback for when DeepGEMM is unavailable or when use_e8m0=False was
    passed to silu_mul_quant_fp8 (E4M3 scales). CUTLASS handles E8M0 weight
    scales (from prepare_weights_for_deepgemm) correctly — they are valid
    float32 values.

    Args:
        x_fp8:     [M, K] float8_e4m3fn, contiguous.
        x_scales:  [M, K//128] float32, column-major E4M3 activation scales,
                   strides (1, M).
        w:         [N, K] weight (fp8, E8M0-requantized by prepare_weights_for_deepgemm).
        w_scale_inv: [N//128, K//128] weight scale.
        out_dtype: output dtype (default bfloat16).

    Returns:
        [M, N] tensor in out_dtype.
    """
    M = x_fp8.shape[0]
    N = w.shape[0]
    if M == 0:
        return torch.empty(M, N, dtype=out_dtype, device=x_fp8.device)
    return torch.ops.vllm.padded_cutlass(
        x_fp8, w, x_scales, w_scale_inv, [128, 128], out_dtype
    )


def fp8_linear_preq_dg(
    x_fp8:    torch.Tensor,        # [M, K] float8_e4m3fn — pre-quantized (E8M0 scales)
    x_scales: torch.Tensor,        # [M, K//128] float32, column-major E8M0 scales
    w:        torch.Tensor,        # [N, K] float8_e4m3fn (E8M0-requantized)
    dg_scale: torch.Tensor,        # DeepGEMM-layout scale from prepare_weights_for_deepgemm
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """FP8 GEMM with pre-quantized E8M0 activations, DeepGEMM backend.

    Used after ``silu_mul_quant_fp8(use_e8m0=True)`` in the chunked MLP path.
    DeepGEMM provides ~20-30% higher throughput than CUTLASS at large M
    (T//2=22528 in the canonical benchmark) due to H100 warp specialization
    and TMA pipelining.

    Args:
        x_fp8:    [M, K] float8_e4m3fn, contiguous, with E8M0 quantization.
        x_scales: [M, K//128] float32, column-major E8M0 activation scales,
                  strides (1, M).  Produced by silu_mul_quant_fp8(use_e8m0=True).
        w:        [N, K] weight (fp8, E8M0-requantized by prepare_weights_for_deepgemm).
        dg_scale: DeepGEMM-format weight scale (TMA-aligned layout).
        out_dtype: output dtype (default bfloat16).

    Returns:
        [M, N] tensor in out_dtype.
    """
    M = x_fp8.shape[0]
    N = w.shape[0]
    if M == 0:
        return torch.empty(M, N, dtype=out_dtype, device=x_fp8.device)
    output = torch.empty((M, N), dtype=out_dtype, device=x_fp8.device)
    torch.ops.vllm.fp8_gemm_nt_op(x_fp8, x_scales, w, dg_scale, output, _DG_E8M0)
    return output


# ── Fused RMSNorm + FP8 E8M0 Activation Quantization ──────────────────────────
#
# iter50: At large prefill batch sizes (T=45056 for 88-seq canonical benchmark),
# fusing RMSNorm with per-token-group fp8 E8M0 quantization eliminates one full
# [T, hidden_size] bfloat16 HBM write+read per layer:
#
#   Pre-attn path (forward_paged):
#     Before: rmsnorm(hidden) → bf16 hidden_normed (write) → fp8_quant (read+write)
#     After:  rms_norm_quant_fp8(hidden) → fp8+scales (write) only
#     Savings: ~738 MB/layer/step × 36×80 = 2.13 TB → ~0.63s speedup
#
#   Post-attn path (forward_paged, T > 20000):
#     Before: fused_add_rms_norm (write residual+normed) → 2× fp8_quant (read+write)
#     After:  add_rms_norm_quant_fp8 × 2 (per half: read attn+res, write residual+fp8)
#     Savings: ~736 MB/layer/step × 36×80 = 2.12 TB → ~0.63s speedup
#
# Total: ~1.26s = ~0.62% improvement (at effective HBM BW 3.35 TB/s).
# Measured microbenchmark: rms_norm_quant_fp8 3.28× faster than separate ops;
# add_rms_norm_quant_fp8 1.89× faster than fused_add_rms_norm + 2× quant.
#
# Output scale format: physical [NUM_GROUPS, T] → return .T view [T, NUM_GROUPS]
# with strides (1, T) — column-major, matching DeepGEMM activation scale format
# (same as silu_mul_quant_fp8). Compatible with fp8_linear_preq_dg.
#
# Used in forward_paged() prefill paths (T > 20000) AND forward_decode_only()
# CUDA graph path (T=88): DRAM savings are negligible at T=88, but each fusion
# eliminates 1 kernel launch per layer (36 layers × 2 fusions = 72 fewer kernels
# per decode step), saving ~360 μs/step × 5120 steps ≈ 1.84s ≈ 0.91%.


@triton.jit
def _rms_norm_quant_fp8_e8m0_kernel(
    x_ptr,           # [T, H] bfloat16 input
    w_ptr,           # [H] bfloat16 norm weight
    fp8_out_ptr,     # [T, H] float8_e4m3fn output (row-major)
    scale_out_ptr,   # [NUM_GROUPS, T] float32 (column-major, physical layout)
    T,               # number of tokens
    H,               # hidden size
    stride_xt,       # stride along token dim = H
    eps: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_H: tl.constexpr,     # = H, must be power of 2
    BLOCK_G: tl.constexpr,     # = 128 (group size for fp8 quant)
    NUM_GROUPS: tl.constexpr,  # = H // BLOCK_G
):
    """One program per token. Fuses RMSNorm + E8M0 fp8 quantization.

    Saves writing [T, H] bf16 hidden_normed + re-reading it for quantization.
    Each program: load H bf16 → RMSNorm → per-group E8M0 quant → store fp8 + scales.
    """
    pid = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)

    # Load input row [H] bf16 → float32
    x = tl.load(x_ptr + pid * stride_xt + offs_h).to(tl.float32)

    # RMSNorm: var = mean(x^2), rstd = 1/sqrt(var + eps)
    rstd = tl.rsqrt(tl.sum(x * x) / H + eps)

    # Load norm weight and compute normalized output
    w = tl.load(w_ptr + offs_h).to(tl.float32)
    x_norm = x * rstd * w  # [BLOCK_H]

    # Per-group E8M0 quantization
    # Reshape [BLOCK_H] → [NUM_GROUPS, BLOCK_G] for per-group absmax
    x_norm_2d = tl.reshape(x_norm, (NUM_GROUPS, BLOCK_G))
    abs_max = tl.maximum(tl.max(tl.abs(x_norm_2d), axis=1), 1e-12)  # [NUM_GROUPS]
    # E8M0: round scale up to nearest power of 2 (required by DeepGEMM)
    scale = tl.math.exp2(tl.ceil(tl.log2(abs_max / FP8_MAX)))        # [NUM_GROUPS]

    # Broadcast scale back to [BLOCK_H] and quantize
    scale_bc = tl.reshape(
        tl.broadcast_to(scale[:, None], (NUM_GROUPS, BLOCK_G)), (BLOCK_H,))
    x_fp8 = tl.clamp(x_norm / scale_bc, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    # Store fp8 output: row-major [T, H]
    tl.store(fp8_out_ptr + pid * H + offs_h, x_fp8)
    # Store scales: physical column-major [NUM_GROUPS, T]: scale[g, t] at g*T + t
    g_indices = tl.arange(0, NUM_GROUPS)
    tl.store(scale_out_ptr + g_indices * T + pid, scale.to(tl.float32))


@triton.jit
def _add_rms_norm_quant_fp8_e8m0_kernel(
    x_ptr,           # [T, H] bfloat16 (attn_out or similar)
    residual_ptr,    # [T, H] bfloat16 (updated in-place: residual += x)
    w_ptr,           # [H] bfloat16 norm weight
    fp8_out_ptr,     # [T, H] float8_e4m3fn output (row-major)
    scale_out_ptr,   # [NUM_GROUPS, T] float32 (column-major, physical layout)
    T,
    H,
    stride_xt,
    stride_rt,
    eps: tl.constexpr,
    FP8_MAX: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_G: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
):
    """One program per token. Fuses residual add + RMSNorm + E8M0 fp8 quantization.

    Updates residual in-place: residual[t] += x[t].
    Saves writing bf16 hidden_normed (from fused_add_rms_norm) + re-reading for quant.
    """
    pid = tl.program_id(0)
    offs_h = tl.arange(0, BLOCK_H)

    # Load x and residual rows → float32
    x = tl.load(x_ptr + pid * stride_xt + offs_h).to(tl.float32)
    r = tl.load(residual_ptr + pid * stride_rt + offs_h).to(tl.float32)

    # Residual add (write back updated residual in bf16)
    r_new = r + x
    tl.store(residual_ptr + pid * stride_rt + offs_h, r_new.to(tl.bfloat16))

    # RMSNorm on updated residual
    rstd = tl.rsqrt(tl.sum(r_new * r_new) / H + eps)
    w = tl.load(w_ptr + offs_h).to(tl.float32)
    x_norm = r_new * rstd * w  # [BLOCK_H]

    # Per-group E8M0 quantization (same as above)
    x_norm_2d = tl.reshape(x_norm, (NUM_GROUPS, BLOCK_G))
    abs_max = tl.maximum(tl.max(tl.abs(x_norm_2d), axis=1), 1e-12)
    scale = tl.math.exp2(tl.ceil(tl.log2(abs_max / FP8_MAX)))
    scale_bc = tl.reshape(
        tl.broadcast_to(scale[:, None], (NUM_GROUPS, BLOCK_G)), (BLOCK_H,))
    x_fp8 = tl.clamp(x_norm / scale_bc, -FP8_MAX, FP8_MAX).to(tl.float8e4nv)

    # Store outputs
    tl.store(fp8_out_ptr + pid * H + offs_h, x_fp8)
    g_indices = tl.arange(0, NUM_GROUPS)
    tl.store(scale_out_ptr + g_indices * T + pid, scale.to(tl.float32))


def rms_norm_quant_fp8(
    x: torch.Tensor,       # [T, H] bfloat16, contiguous
    weight: torch.Tensor,  # [H] bfloat16
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused RMSNorm + E8M0 fp8 quantization.

    Replaces rmsnorm(x) → hidden_normed then fp8_quant(hidden_normed) with a
    single kernel pass that reads x once and writes fp8+scales directly.

    Args:
        x:      [T, H] bfloat16, contiguous. (H must be a power of 2.)
        weight: [H] bfloat16 RMSNorm weight.
        eps:    RMSNorm epsilon.

    Returns:
        fp8_out: [T, H] float8_e4m3fn, row-major.
        scales:  [T, H//128] float32, column-major strides (1, T).
                 Compatible with fp8_linear_preq_dg (DeepGEMM).
    """
    assert x.ndim == 2 and x.is_contiguous(), "x must be 2D contiguous"
    T, H = x.shape
    BLOCK_G = 128
    NUM_GROUPS = H // BLOCK_G
    fp8_out = torch.empty(T, H, device=x.device, dtype=torch.float8_e4m3fn)
    # Physical [NUM_GROUPS, T]: scale[g, t] at g*T + t; return .T = [T, NUM_GROUPS] strides (1, T)
    scales_storage = torch.empty(NUM_GROUPS, T, device=x.device, dtype=torch.float32)
    _rms_norm_quant_fp8_e8m0_kernel[(T,)](
        x, weight, fp8_out, scales_storage,
        T, H, x.stride(0),
        eps=eps, FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_H=H, BLOCK_G=BLOCK_G, NUM_GROUPS=NUM_GROUPS,
    )
    return fp8_out, scales_storage.T  # [T, H//128] with strides (1, T)


def add_rms_norm_quant_fp8(
    x: torch.Tensor,        # [T, H] bfloat16, contiguous (attn_out slice)
    residual: torch.Tensor, # [T, H] bfloat16, contiguous — updated in-place
    weight: torch.Tensor,   # [H] bfloat16
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused add + RMSNorm + E8M0 fp8 quantization. Updates residual in-place.

    Replaces vllm fused_add_rms_norm (which writes bf16 hidden_normed) + two
    per_token_group_quant_fp8 calls (which read hidden_normed) with a single
    pass that reads x+residual once and writes residual + fp8+scales.

    Use once per half-chunk in the T>20000 chunked MLP path: each call processes
    T//2 tokens and produces scales with strides (1, T//2) — correct for DeepGEMM.

    Args:
        x:        [T, H] bfloat16, contiguous (half-chunk of attn_out).
        residual: [T, H] bfloat16, contiguous — updated in-place with residual + x.
        weight:   [H] bfloat16 RMSNorm weight.
        eps:      RMSNorm epsilon.

    Returns:
        fp8_out: [T, H] float8_e4m3fn, row-major.
        scales:  [T, H//128] float32, column-major strides (1, T).
                 Compatible with fp8_linear_preq_dg (DeepGEMM).
    """
    assert x.ndim == 2 and x.is_contiguous(), "x must be 2D contiguous"
    assert residual.ndim == 2 and residual.is_contiguous(), "residual must be 2D contiguous"
    T, H = x.shape
    BLOCK_G = 128
    NUM_GROUPS = H // BLOCK_G
    fp8_out = torch.empty(T, H, device=x.device, dtype=torch.float8_e4m3fn)
    scales_storage = torch.empty(NUM_GROUPS, T, device=x.device, dtype=torch.float32)
    _add_rms_norm_quant_fp8_e8m0_kernel[(T,)](
        x, residual, weight, fp8_out, scales_storage,
        T, H, x.stride(0), residual.stride(0),
        eps=eps, FP8_MAX=_FP8_E4M3_MAX,
        BLOCK_H=H, BLOCK_G=BLOCK_G, NUM_GROUPS=NUM_GROUPS,
    )
    return fp8_out, scales_storage.T  # [T, H//128] with strides (1, T)
