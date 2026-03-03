"""Paged KV cache variant of QwenModel.

Uses flash attention (flash_attn_varlen_prefill for prefill,
paged_flash_attn_decode for decode) with a PagedKVCache instead of
the slot-based KVCacheBatched.

Key differences from QwenModel:
- Tokens are processed as a flat sequence [total_tokens, hidden_size]
- Attention paths split between prefill (varlen flash) and decode (paged flash)
- KV written to paged physical blocks once per layer via write_kv_to_blocks
"""
from __future__ import annotations

import gc
from dataclasses import dataclass, field
from typing import Optional

import torch
import torch.nn.functional as F

from inference.kernels.flash_attn import (
    _build_prefill_csr,
    _FA3_DECODE_AVAILABLE,
    _fa3_get_scheduler_meta,
    fa3_paged_decode_fp8,
    fa3_paged_prefill_fp8,
    flash_attn_chunked_prefill,
    flash_attn_varlen_prefill,
    paged_flash_attn_decode_fi,
    paged_flash_attn_decode_splitk as paged_flash_attn_decode,
    plan_flashinfer_decode,
    plan_flashinfer_prefill,
    split_qkv,
    split_qkv_cast_fp8,
    qk_norm_rope_split_cast_fp8,
    qk_norm_rope_split_cast_fp8_write_kv,
    write_kv_to_blocks,
)
from inference.kernels.fp8_gemm import (
    _DG_SUPPORTED,
    _DG_E8M0,
    fp8_linear,
    fp8_linear_preq,
    fp8_linear_preq_dg,
    per_token_quant_fp8_e8m0_decode,
    prepare_weights_for_deepgemm,
    rms_norm_quant_fp8,
    add_rms_norm_quant_fp8,
    silu_mul_quant_fp8,
    silu_mul_quant_fp8_decode,
)
from inference.kernels.lm_head import lm_head
from inference.kernels.mlp_swiglu import silu_mul, silu_mul_fused
from inference.kernels.paged_kv_cache import PagedKVCache, gather_kv_from_blocks
from inference.kernels.rmsnorm import rmsnorm
from inference.kernels.rope import apply_rope, apply_rope_flat, apply_rope_flat_cached
from inference.models.qwen import QwenModel, QwenTransformerBlock

try:
    from vllm._custom_ops import fused_qk_norm_rope as _vllm_fused_qk_norm_rope
    _FUSED_QKR = True
except (ImportError, AttributeError):
    _FUSED_QKR = False

try:
    from vllm._custom_ops import fused_add_rms_norm as _vllm_fused_add_rms_norm
    _FUSED_ARN = True
except (ImportError, AttributeError):
    _FUSED_ARN = False


# ── sequence metadata ──────────────────────────────────────────────────────────

@dataclass
class SequenceMetadata:
    """Describes a mixed prefill + decode batch for one forward pass step.

    Layout of the flat token tensor:
        [prefill_tokens_seq0 | ... | prefill_tokens_seqN | decode_token_seq0 | ...]
    """

    # Prefill sequences (tokens at the front of the flat input)
    prefill_seq_ids: list[int]
    prefill_query_lens: list[int]      # tokens contributed this step per seq
    prefill_context_lens: list[int]    # prior cached tokens (0 for fresh prefill)

    # Decode sequences (one token each, at the back of the flat input)
    decode_seq_ids: list[int]
    decode_context_lens: list[int]     # valid KV length BEFORE this step

    # GPU tensors (built by the runtime before the forward pass)
    block_tables: torch.Tensor         # [n_seqs, max_blocks] int32
    token_to_seq: torch.Tensor         # [total_tokens] int32 — local seq idx
    token_positions: torch.Tensor      # [total_tokens] int32 absolute positions
    cu_prefill_seqlens: torch.Tensor   # [n_prefill + 1] int32 for varlen prefill

    # Chunked prefill: True if this chunk is the last for that seq.
    # None means "treat all as last chunk" (full-prefill / legacy usage).
    prefill_is_last_chunk: Optional[list[bool]] = None

    @property
    def n_prefill(self) -> int:
        return len(self.prefill_seq_ids)

    @property
    def n_decode(self) -> int:
        return len(self.decode_seq_ids)

    @property
    def n_seqs(self) -> int:
        return self.n_prefill + self.n_decode

    @property
    def n_prefill_tokens(self) -> int:
        return sum(self.prefill_query_lens)

    @property
    def max_prefill_seqlen(self) -> int:
        return max(self.prefill_query_lens) if self.prefill_query_lens else 0


# ── helper ─────────────────────────────────────────────────────────────────────

def _repeat_kv_flat(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """GQA expansion for flat tokens: [T, H_kv, D] → [T, H_q, D]."""
    if n_rep == 1:
        return x
    T, H, D = x.shape
    return x.unsqueeze(2).expand(T, H, n_rep, D).reshape(T, H * n_rep, D)


# ── paged transformer block ────────────────────────────────────────────────────

class QwenPagedTransformerBlock(QwenTransformerBlock):
    """Single Qwen3 decoder layer using paged KV cache and flash attention.

    Inherits all weight attributes from QwenTransformerBlock; only the
    forward path differs.
    """

    def forward_paged(
        self,
        hidden: torch.Tensor,           # [total_tokens, hidden_size]
        positions: torch.Tensor,        # [total_tokens] int64
        kv_cache: PagedKVCache,
        meta: SequenceMetadata,
        layer_idx: int,
        context_lens_after: Optional[torch.Tensor],  # [n_decode] int32, AFTER write
        # Prefill cu_seqlens precomputed once by QwenPagedModel.forward_paged:
        pf_cu_q:    Optional[torch.Tensor] = None,   # [n_prefill+1] int32
        pf_cu_kv:   Optional[torch.Tensor] = None,   # [n_prefill+1] int32
        pf_ctx_off: Optional[torch.Tensor] = None,   # [n_prefill] int32
        pf_max_q:   int = 0,
        pf_all_fresh: bool = True,                   # True when all ctx_lens == 0
        fi_wrapper=None,                             # pre-planned FlashInfer decode wrapper
        fi_prefill_wrapper=None,                     # pre-planned FlashInfer prefill wrapper
        fa3_prefill_meta=None,                       # (block_tables_pf, cu_q, seqused_k, max_sq, max_sk) or None
        fa3_eager_decode_meta=None,                  # (cu_q, q_ds, k_ds, v_ds, sched, max_sl_k) or None — iter82
        rope_cos: "torch.Tensor | None" = None,     # [max_seq_len, HALF_DIM] precomputed cos
        rope_sin: "torch.Tensor | None" = None,     # [max_seq_len, HALF_DIM] precomputed sin
        rope_cos_sin: "torch.Tensor | None" = None, # [max_seq_len, head_dim] for fused_qk_norm_rope
        prev_mlp_out: "torch.Tensor | None" = None,  # iter88: deferred MLP output from previous layer
    ) -> "tuple[torch.Tensor, torch.Tensor]":  # (residual, mlp_out) — add deferred to next layer
        T = hidden.shape[0]
        n_pt = meta.n_prefill_tokens
        residual = hidden

        # ── pre-attn norm ────────────────────────────────────────────────────
        # iter50: When DeepGEMM is available, fuse rmsnorm + fp8 quantization
        # into a single Triton kernel pass, skipping the bf16 hidden_normed write.
        # Saves ~738 MB/layer/step × 36×80 = 2.13 TB → ~0.63s speedup.
        # _fuse_preattn_q=True: hidden stays as-is (un-normed); fp8 produced directly.
        # _fuse_preattn_q=False: hidden = normed bf16 (standard path).
        _fuse_preattn_q = self.is_fp8 and _DG_SUPPORTED
        if not _fuse_preattn_q:
            if prev_mlp_out is not None:
                hidden = hidden + prev_mlp_out
                residual = hidden
            hidden = rmsnorm(hidden, self.input_layernorm_weight, self.rms_norm_eps)

        # ── Q / K / V projections via weight-view slices ─────────────────────
        # Use 3 separate GEMMs on contiguous row-slices of qkv_weight.
        # Each output is contiguous → no .contiguous() needed downstream.
        # This is faster than 1 fused GEMM + 3 copies for large T (prefill).
        # forward_decode_only keeps the 1-GEMM fused path for CUDA graph.
        q_size  = self.num_attention_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        _fused_qkr = False
        if self.is_fp8:
            if _fuse_preattn_q:
                # Fused rmsnorm + E8M0 fp8 quant: directly produce fp8_hidden.
                # Skips writing [T, H] bf16 hidden_normed — DeepGEMM reads fp8 directly.
                # iter88: fuse prev-layer residual add into norm+quant (saves 1 kernel/layer).
                if prev_mlp_out is not None:
                    hidden_fp8, hidden_scales = add_rms_norm_quant_fp8(
                        prev_mlp_out, hidden, self.input_layernorm_weight, self.rms_norm_eps)
                    # hidden (== residual, aliased) modified in-place: hidden += prev_mlp_out.
                else:
                    hidden_fp8, hidden_scales = rms_norm_quant_fp8(
                        hidden, self.input_layernorm_weight, self.rms_norm_eps)
                qkv = fp8_linear_preq_dg(hidden_fp8, hidden_scales, self.qkv_weight, self.qkv_dg_scale)
                del hidden_fp8, hidden_scales
            else:
                qkv = fp8_linear(
                    hidden, self.qkv_weight, self.qkv_scale_inv,
                    _dg_scale=self.qkv_dg_scale,
                )
            # [T, q_size + 2*kv_size] contiguous
            # Fused QK norm + RoPE
            if self.has_qk_norm and rope_cos_sin is not None and _FUSED_QKR:
                _vllm_fused_qk_norm_rope(
                    qkv,
                    self.num_attention_heads, self.num_kv_heads, self.num_kv_heads,
                    self.head_dim, self.rms_norm_eps,
                    self.q_norm_weight, self.k_norm_weight,
                    rope_cos_sin, True,  # is_neox=True: split-half (neox) style for Qwen3
                    positions,
                )
                _fused_qkr = True
            # iter58: fused split+fp8 cast (FA3 + fp8 KV + _fused_qkr).
            # iter87: extend to mixed prefill+decode steps (was pure-prefill only).
            # FA3 prefill and FA3 eager decode both accept fp8 Q (skip internal cast).
            # K/V written directly as fp8 → skip 2 k.to(fp8)/v.to(fp8) casts/layer.
            # Saves 4 kernel launches/layer × 36 layers = 144 kernels per mixed step.
            _kv_store_dtype = kv_cache.key_cache.dtype
            _use_split_fp8 = (
                _fused_qkr
                and fa3_prefill_meta is not None
                and (meta.n_decode == 0 or fa3_eager_decode_meta is not None)
                and _kv_store_dtype == torch.float8_e4m3fn
            )
            if _use_split_fp8:
                q, k, v = split_qkv_cast_fp8(qkv, q_size, kv_size)
            else:
                q, k, v = split_qkv(qkv, q_size, kv_size)
            del qkv  # free [T, 6144] bf16 = 1.053 GiB after split
            q = q.view(T, self.num_attention_heads, self.head_dim)
            k = k.view(T, self.num_kv_heads, self.head_dim)
            v = v.view(T, self.num_kv_heads, self.head_dim)
        else:
            q = F.linear(hidden, self.qkv_weight[:q_size]).view(
                T, self.num_attention_heads, self.head_dim)
            k = F.linear(hidden, self.qkv_weight[q_size : q_size + kv_size]).view(
                T, self.num_kv_heads, self.head_dim)
            v = F.linear(hidden, self.qkv_weight[q_size + kv_size :]).view(
                T, self.num_kv_heads, self.head_dim)

        if not _fused_qkr:
            # ── QK norm (Qwen3) ──────────────────────────────────────────────────
            if self.has_qk_norm and self.q_norm_weight is not None:
                q = rmsnorm(
                    q.reshape(-1, self.head_dim),
                    self.q_norm_weight, self.rms_norm_eps,
                ).view(T, self.num_attention_heads, self.head_dim)
                k = rmsnorm(
                    k.reshape(-1, self.head_dim),
                    self.k_norm_weight, self.rms_norm_eps,
                ).view(T, self.num_kv_heads, self.head_dim)

            # ── RoPE (flat-token kernel — no permute+copy overhead) ─────────────
            # Cached path: table lookup eliminates tl.exp+tl.cos+tl.sin per program.
            # Fallback: on-the-fly transcendentals (used if tables not precomputed).
            if rope_cos is not None:
                q = apply_rope_flat_cached(q, positions, rope_cos, rope_sin)
                k = apply_rope_flat_cached(k, positions, rope_cos, rope_sin)
            else:
                q = apply_rope_flat(q, positions, theta=self.rope_theta)  # [T, H_q, D]
                k = apply_rope_flat(k, positions, theta=self.rope_theta)  # [T, H_kv, D]

        # ── Write K/V to paged blocks ────────────────────────────────────────
        # Cast to KV cache dtype if needed (e.g. fp8 — halves attention bandwidth)
        kv_store_dtype = kv_cache.key_cache.dtype
        k_store = k.to(kv_store_dtype) if kv_store_dtype != k.dtype else k
        v_store = v.to(kv_store_dtype) if kv_store_dtype != v.dtype else v
        write_kv_to_blocks(
            layer_idx, k_store, v_store,
            kv_cache.key_cache, kv_cache.val_cache,
            meta.token_to_seq, meta.token_positions,
            meta.block_tables, kv_cache.block_size,
        )

        # ── Prefill attention ─────────────────────────────────────────────────
        prefill_out = None
        if meta.n_prefill > 0:
            if fa3_prefill_meta is not None:
                # FA3 paged fp8 prefill — 3.35× faster than FlashInfer paged fp8.
                # write_kv_to_blocks already wrote current chunk → paged cache,
                # so the full KV context (ctx + current chunk) is in the paged cache.
                block_tables_pf, cu_q, seqused_k, max_sq, max_sk = fa3_prefill_meta
                prefill_out = fa3_paged_prefill_fp8(
                    q[:n_pt],
                    kv_cache.key_cache[layer_idx],
                    kv_cache.val_cache[layer_idx],
                    block_tables_pf, cu_q, seqused_k, max_sq, max_sk,
                    scale=1.0 / (self.head_dim ** 0.5),
                )  # [n_pt, H_q, D] bfloat16

            if prefill_out is None and fi_prefill_wrapper is not None:
                # FlashInfer paged prefill: reads K/V directly from paged blocks.
                # write_kv_to_blocks already wrote current chunk → paged cache,
                # so no gather or torch.cat needed.
                # use_fp16_qk_reduction=True (set during plan) handles fp8 KV
                # without requiring Q to be cast to fp8.
                prefill_out = fi_prefill_wrapper.run(
                    q[:n_pt],
                    (kv_cache.key_cache[layer_idx], kv_cache.val_cache[layer_idx]),
                )  # [n_pt, H_q, D]

            if prefill_out is None:
              if pf_all_fresh:
                # Fallback (no FlashInfer/FA3): fresh prefill
                flat_k = k[:n_pt].contiguous()
                flat_v = v[:n_pt].contiguous()
                prefill_out = flash_attn_chunked_prefill(
                    q[:n_pt], flat_k, flat_v,
                    pf_cu_q, pf_cu_kv, pf_ctx_off,
                    max_query_len=pf_max_q,
                    kv_group_size=self.kv_group_size,
                )

              elif (len(set(meta.prefill_context_lens)) == 1 and
                  len(set(meta.prefill_query_lens)) == 1):
                # Fallback: batched gather path
                ctx_len   = meta.prefill_context_lens[0]
                chunk_len = meta.prefill_query_lens[0]
                n_bs      = kv_cache.block_size
                n_blocks_ctx = (ctx_len + n_bs - 1) // n_bs
                n_seqs_p  = meta.n_prefill
                H_kv = k.shape[1]
                D    = k.shape[2]
                block_ids = (
                    meta.block_tables[:n_seqs_p, :n_blocks_ctx]
                    .reshape(-1).to(torch.int64)
                )
                def _batch_gather(cache_layer):
                    # cache_layer: [total_blocks, block_size, H_kv, D]  (NHD — no permute needed)
                    blks = cache_layer[block_ids].reshape(
                        n_seqs_p, n_blocks_ctx * n_bs, H_kv, D
                    )
                    gathered = blks[:, :ctx_len].contiguous()
                    # Cast fp8 cache back to compute dtype for attention
                    return gathered.to(hidden.dtype) if gathered.dtype != hidden.dtype else gathered
                prior_k = _batch_gather(kv_cache.key_cache[layer_idx])
                prior_v = _batch_gather(kv_cache.val_cache[layer_idx])
                curr_k = k[:n_pt].reshape(n_seqs_p, chunk_len, H_kv, D)
                curr_v = v[:n_pt].reshape(n_seqs_p, chunk_len, H_kv, D)
                flat_k = torch.cat([prior_k, curr_k], dim=1).reshape(n_seqs_p*(ctx_len+chunk_len), H_kv, D)
                flat_v = torch.cat([prior_v, curr_v], dim=1).reshape(n_seqs_p*(ctx_len+chunk_len), H_kv, D)
                prefill_out = flash_attn_chunked_prefill(
                    q[:n_pt], flat_k, flat_v,
                    pf_cu_q, pf_cu_kv, pf_ctx_off,
                    max_query_len=pf_max_q,
                    kv_group_size=self.kv_group_size,
                )

              else:
                # Fallback: per-seq loop
                kv_parts_k: list[torch.Tensor] = []
                kv_parts_v: list[torch.Tensor] = []
                tok_off = 0
                for i, seq_id in enumerate(meta.prefill_seq_ids):
                    query_len = meta.prefill_query_lens[i]
                    ctx_len   = meta.prefill_context_lens[i]
                    k_i = k[tok_off : tok_off + query_len]
                    v_i = v[tok_off : tok_off + query_len]
                    tok_off += query_len
                    if ctx_len == 0:
                        kv_parts_k.append(k_i)
                        kv_parts_v.append(v_i)
                    else:
                        blk_tbl = kv_cache._block_tables[seq_id]
                        ctx_k = gather_kv_from_blocks(kv_cache.key_cache[layer_idx], blk_tbl, ctx_len, kv_cache.block_size)
                        ctx_v = gather_kv_from_blocks(kv_cache.val_cache[layer_idx], blk_tbl, ctx_len, kv_cache.block_size)
                        # Cast fp8 cache reads back to compute dtype
                        if ctx_k.dtype != hidden.dtype:
                            ctx_k = ctx_k.to(hidden.dtype)
                            ctx_v = ctx_v.to(hidden.dtype)
                        kv_parts_k.append(torch.cat([ctx_k, k_i], dim=0))
                        kv_parts_v.append(torch.cat([ctx_v, v_i], dim=0))
                flat_k = torch.cat(kv_parts_k, dim=0) if len(kv_parts_k) > 1 else kv_parts_k[0]
                flat_v = torch.cat(kv_parts_v, dim=0) if len(kv_parts_v) > 1 else kv_parts_v[0]
                prefill_out = flash_attn_chunked_prefill(
                    q[:n_pt], flat_k, flat_v,
                    pf_cu_q, pf_cu_kv, pf_ctx_off,
                    max_query_len=pf_max_q,
                    kv_group_size=self.kv_group_size,
                )

        # ── Decode attention ──────────────────────────────────────────────────
        decode_out = None
        if meta.n_decode > 0:
            decode_bt = meta.block_tables[meta.n_prefill:]  # [n_decode, max_blocks]
            # iter82: FA3 eager decode — faster than FlashInfer for fp8 paged decode
            if fa3_eager_decode_meta is not None:
                _cu_q, _q_ds, _k_ds, _v_ds, _sched, _max_sl_k = fa3_eager_decode_meta
                decode_out = fa3_paged_decode_fp8(
                    q[n_pt:],
                    kv_cache.key_cache[layer_idx],
                    kv_cache.val_cache[layer_idx],
                    decode_bt,
                    _cu_q,
                    context_lens_after,
                    _q_ds, _k_ds, _v_ds,
                    _sched,
                    scale=1.0 / (self.head_dim ** 0.5),
                    max_seqlen_k=_max_sl_k,
                )
            elif fi_wrapper is not None:
                # fi_wrapper is non-None only when already planned — run-only (no re-plan per layer)
                decode_out = paged_flash_attn_decode_fi(
                    q[n_pt:],
                    kv_cache.key_cache[layer_idx],
                    kv_cache.val_cache[layer_idx],
                    decode_bt,
                    context_lens_after,
                    kv_group_size=self.kv_group_size,
                    block_size=kv_cache.block_size,
                    wrapper=fi_wrapper,
                )
            else:
                decode_out = paged_flash_attn_decode(
                    q[n_pt:],
                    kv_cache.key_cache[layer_idx],
                    kv_cache.val_cache[layer_idx],
                    decode_bt,
                    context_lens_after,
                    kv_group_size=self.kv_group_size,
                    block_size=kv_cache.block_size,
                )  # [n_decode, H_q, D]

        # ── Combine and reshape ───────────────────────────────────────────────
        if prefill_out is not None and decode_out is not None:
            attn_out = torch.cat([prefill_out, decode_out], dim=0)
        elif prefill_out is not None:
            attn_out = prefill_out
        else:
            attn_out = decode_out

        # [T, H_q, D] → [T, H_q * D] → [T, hidden_size]
        attn_out = attn_out.contiguous().view(T, self.num_attention_heads * self.head_dim)
        # Free Q/K/V tensors — no longer needed after attention.
        # Important for large T (chunk_size=1024): frees 3 × [T,H] bf16 ≈ 1.1 GB.
        # (qkv is already deleted at the split site above)
        del q, k, v
        if self.is_fp8:
            attn_out = fp8_linear(attn_out, self.o_proj_weight, self.o_proj_scale_inv,
                                  _dg_scale=self.o_proj_dg_scale)
        else:
            attn_out = F.linear(attn_out, self.o_proj_weight)

        # ── MLP ─────────────────────────────────────────────────────────────
        # iter50 fast path: fuse add+rmsnorm+fp8quant per chunk.
        # iter84: extend fused path to ALL T (not just T>20000).  For mixed
        # prefill+decode steps (T~1111), this replaces the unfused path
        # (_vllm_fused_add_rms_norm → fp8_linear with internal quant) with the
        # fully-fused path (add_rms_norm_quant_fp8 → fp8_linear_preq_dg), saving
        # 2 kernel launches/layer (72 total) and ~1.3 GB BW/step.
        # Chunk size capped at 22528 tokens for large T to avoid OOM.
        _MLP_CHUNK = 22528
        if self.is_fp8 and _DG_SUPPORTED and _FUSED_ARN:
            ff = self.intermediate_size
            n_chunks = max(1, (T + _MLP_CHUNK - 1) // _MLP_CHUNK)
            chunk_sz = (T + n_chunks - 1) // n_chunks
            hidden_mlp = torch.empty_like(attn_out)  # [T, H] bf16
            for ci in range(n_chunks):
                s = ci * chunk_sz
                e = min(s + chunk_sz, T)
                # Fused: add residual[s:e] + attn_out[s:e], rmsnorm, E8M0 fp8 quant.
                # residual[s:e] updated in-place with (residual + attn_out).
                gate_fp8, gate_sc = add_rms_norm_quant_fp8(
                    attn_out[s:e], residual[s:e],
                    self.post_attn_layernorm_weight, self.rms_norm_eps)
                gate_up_c = fp8_linear_preq_dg(
                    gate_fp8, gate_sc, self.gate_up_weight, self.gate_up_dg_scale)
                silu_fp8, silu_scales = silu_mul_quant_fp8(gate_up_c, use_e8m0=_DG_E8M0)
                del gate_up_c, gate_fp8
                if self.down_proj_dg_scale is not None:
                    hidden_mlp[s:e] = fp8_linear_preq_dg(
                        silu_fp8, silu_scales, self.down_proj_weight, self.down_proj_dg_scale)
                else:
                    hidden_mlp[s:e] = fp8_linear_preq(
                        silu_fp8, silu_scales, self.down_proj_weight, self.down_proj_scale_inv)
                del silu_fp8
            hidden = hidden_mlp
            # residual is fully updated in-place (both halves) — ready for final add
        else:
            # Standard path: fused_add_rms_norm then chunked or non-chunked MLP.
            if _FUSED_ARN:
                _vllm_fused_add_rms_norm(attn_out, residual, self.post_attn_layernorm_weight, self.rms_norm_eps)
                hidden = attn_out   # normed pre-MLP input; residual holds post-attn unnormed
            else:
                hidden = residual + attn_out
                residual = hidden
                hidden = rmsnorm(hidden, self.post_attn_layernorm_weight, self.rms_norm_eps)
            if self.is_fp8:
                ff = self.intermediate_size
                if T > 20000:
                    # Chunked MLP (reached only if _FUSED_ARN=False or _DG_SUPPORTED=False).
                    half = (T + 1) // 2
                    hidden_mlp = torch.empty_like(hidden)
                    for s in (0, half):
                        e = min(s + half, T)
                        gate_up_c = fp8_linear(hidden[s:e], self.gate_up_weight,
                                               self.gate_up_scale_inv, _dg_scale=self.gate_up_dg_scale)
                        silu_fp8, silu_scales = silu_mul_quant_fp8(gate_up_c, use_e8m0=_DG_E8M0)
                        del gate_up_c
                        if _DG_SUPPORTED and self.down_proj_dg_scale is not None:
                            hidden_mlp[s:e] = fp8_linear_preq_dg(silu_fp8, silu_scales,
                                                                  self.down_proj_weight,
                                                                  self.down_proj_dg_scale)
                        else:
                            hidden_mlp[s:e] = fp8_linear_preq(silu_fp8, silu_scales,
                                                               self.down_proj_weight,
                                                               self.down_proj_scale_inv)
                    hidden = hidden_mlp
                else:
                    gate_up = fp8_linear(hidden, self.gate_up_weight, self.gate_up_scale_inv,
                                         _dg_scale=self.gate_up_dg_scale)
                    silu_out = silu_mul_fused(gate_up)
                    del gate_up
                    hidden = fp8_linear(silu_out, self.down_proj_weight,
                                        self.down_proj_scale_inv, _dg_scale=self.down_proj_dg_scale)
            else:
                ff = self.intermediate_size
                gate = F.linear(hidden, self.gate_up_weight[:ff])
                up   = F.linear(hidden, self.gate_up_weight[ff:])
                hidden = F.linear(silu_mul(gate, up), self.down_proj_weight)
        # iter88: defer residual add to next layer's input norm (fused there).
        return residual, hidden

    def forward_decode_only(
        self,
        hidden: torch.Tensor,               # [B, hidden_size]
        write_positions: torch.Tensor,      # [B] int64  (= ctx before write)
        context_lens_after: torch.Tensor,   # [B] int32  (= ctx + 1, for attention)
        block_tables: torch.Tensor,         # [B, max_blocks] int32
        tok2seq: torch.Tensor,              # [B] int32  (= arange(B))
        kv_cache: PagedKVCache,
        layer_idx: int,
        fi_cg_wrapper=None,                 # pre-planned CUDAGraphBatchDecodeWrapper or None
        fa3_decode_meta=None,               # 6-tuple from build_fa3_decode_meta_buf, or None
        rope_cos: "torch.Tensor | None" = None,
        rope_sin: "torch.Tensor | None" = None,
        rope_cos_sin: "torch.Tensor | None" = None, # [max_seq_len, head_dim] for fused_qk_norm_rope
        write_positions_i32: "torch.Tensor | None" = None,  # iter77: pre-cast int32 positions
        prev_mlp_out: "torch.Tensor | None" = None,  # iter88: deferred MLP output from previous layer
    ) -> "tuple[torch.Tensor, torch.Tensor]":  # (residual, mlp_out) — add deferred to next layer
        """CUDA-graph-capturable decode-only layer forward.

        All inputs are pre-allocated static GPU tensors — no Python-list→tensor
        conversions happen here, making this safe to capture in a CUDAGraph.
        """
        B = hidden.shape[0]
        residual = hidden
        # Fused RMSNorm + fp8 quant (saves 1 kernel launch/layer vs separate ops).
        # Only when DG GEMM is available so we can skip the internal re-quant in fp8_linear.
        _fused_rn = self.is_fp8 and _DG_SUPPORTED and self.qkv_dg_scale is not None
        if _fused_rn:
            # iter88: fuse prev-layer residual add into norm+quant.
            if prev_mlp_out is not None:
                _hidden_q, _hidden_sc = add_rms_norm_quant_fp8(
                    prev_mlp_out, hidden, self.input_layernorm_weight, self.rms_norm_eps)
            else:
                _hidden_q, _hidden_sc = rms_norm_quant_fp8(hidden, self.input_layernorm_weight, self.rms_norm_eps)
        else:
            if prev_mlp_out is not None:
                hidden = hidden + prev_mlp_out
                residual = hidden
            hidden = rmsnorm(hidden, self.input_layernorm_weight, self.rms_norm_eps)

        q_size  = self.num_attention_heads * self.head_dim
        kv_size = self.num_kv_heads * self.head_dim
        _fused_qkr = False
        _kv_written = False
        if self.is_fp8:
            # One fused GEMM → [B, q_size + 2*kv_size]
            # DeepGEMM used when available (qkv_dg_scale set at load time).
            if _fused_rn:
                qkv = fp8_linear_preq_dg(_hidden_q, _hidden_sc, self.qkv_weight, self.qkv_dg_scale)
                del _hidden_q, _hidden_sc
            else:
                qkv = fp8_linear(hidden, self.qkv_weight, self.qkv_scale_inv,
                                 _dg_scale=self.qkv_dg_scale)
            # iter103: fuse QK norm + RoPE + split + fp8 cast for decode.
            # At T=88, grid=(88, 48)=4224 programs — well-suited for decode.
            # Replaces 2 kernel launches (vllm_fused_qk_norm_rope + split_qkv_cast_fp8)
            # with 1 Triton kernel, saving ~5-10µs/layer × 36 = 180-360µs/step.
            # Dead-end for prefill (iter59: too slow at T=22528) but efficient for decode.
            _use_fused_decode_qkr = (
                self.has_qk_norm and rope_cos_sin is not None
                and fa3_decode_meta is not None
                and kv_cache.key_cache.dtype == torch.float8_e4m3fn
            )
            # iter111: fused QK norm + RoPE + split + fp8 + KV cache write.
            # Saves 1 kernel launch/layer (write_kv_to_blocks) = 36/step.
            if _use_fused_decode_qkr:
                _q_flat = qk_norm_rope_split_cast_fp8_write_kv(
                    qkv, self.q_norm_weight, self.k_norm_weight,
                    rope_cos_sin, write_positions,
                    q_size, kv_size, self.rms_norm_eps,
                    self.num_attention_heads, self.num_kv_heads, self.head_dim,
                    kv_cache.key_cache[layer_idx], kv_cache.val_cache[layer_idx],
                    block_tables, kv_cache.block_size,
                )
                q = _q_flat.view(B, self.num_attention_heads, self.head_dim)
                _fused_qkr = True
                _kv_written = True
            elif (self.has_qk_norm and rope_cos_sin is not None and _FUSED_QKR):
                # Fallback: 2-kernel path (vllm CUDA QKR + Triton split+fp8)
                _vllm_fused_qk_norm_rope(
                    qkv,
                    self.num_attention_heads, self.num_kv_heads, self.num_kv_heads,
                    self.head_dim, self.rms_norm_eps,
                    self.q_norm_weight, self.k_norm_weight,
                    rope_cos_sin, True,  # is_neox=True: split-half (neox) style for Qwen3
                    write_positions,
                )
                _fused_qkr = True
            if not _use_fused_decode_qkr and fa3_decode_meta is not None and kv_cache.key_cache.dtype == torch.float8_e4m3fn:
                # iter57: fused split + fp8 cast — 6 kernel launches → 1
                # (3×.contiguous + k.to(fp8) + v.to(fp8) + q.to(fp8) inside FA3)
                # k/v are already fp8 → kv_store_dtype == k.dtype check below skips cast
                _q_flat, _k_fp8, _v_fp8 = split_qkv_cast_fp8(qkv, q_size, kv_size)
                q = _q_flat.view(B, self.num_attention_heads, self.head_dim)
                k = _k_fp8.view(B, self.num_kv_heads, self.head_dim)
                v = _v_fp8.view(B, self.num_kv_heads, self.head_dim)
            elif not _use_fused_decode_qkr:
                q = qkv[:, :q_size].contiguous().view(B, self.num_attention_heads, self.head_dim)
                k = qkv[:, q_size:q_size + kv_size].contiguous().view(B, self.num_kv_heads, self.head_dim)
                v = qkv[:, q_size + kv_size:].contiguous().view(B, self.num_kv_heads, self.head_dim)
        else:
            qkv = F.linear(hidden, self.qkv_weight)
            q_raw, k_raw, v_raw = qkv.split([q_size, kv_size, kv_size], dim=-1)
            q = q_raw.contiguous().view(B, self.num_attention_heads, self.head_dim)
            k = k_raw.contiguous().view(B, self.num_kv_heads, self.head_dim)
            v = v_raw.contiguous().view(B, self.num_kv_heads, self.head_dim)

        if not _fused_qkr:
            if self.has_qk_norm and self.q_norm_weight is not None:
                q = rmsnorm(q.reshape(-1, self.head_dim), self.q_norm_weight, self.rms_norm_eps).view(B, self.num_attention_heads, self.head_dim)
                k = rmsnorm(k.reshape(-1, self.head_dim), self.k_norm_weight, self.rms_norm_eps).view(B, self.num_kv_heads, self.head_dim)

            # RoPE: flat kernel — [B, H, D] treated as T=B flat tokens, positions [B]
            if rope_cos is not None:
                q = apply_rope_flat_cached(q, write_positions, rope_cos, rope_sin)
                k = apply_rope_flat_cached(k, write_positions, rope_cos, rope_sin)
            else:
                q = apply_rope_flat(q, write_positions, theta=self.rope_theta)
                k = apply_rope_flat(k, write_positions, theta=self.rope_theta)

        # Cast to KV cache dtype if needed (fp8 KV cache path)
        # iter111: skip when fused kernel already wrote KV directly to cache.
        if not _kv_written:
            kv_store_dtype = kv_cache.key_cache.dtype
            k_store = k.to(kv_store_dtype) if kv_store_dtype != k.dtype else k
            v_store = v.to(kv_store_dtype) if kv_store_dtype != v.dtype else v
            # iter77: use pre-cast int32 positions (cast once before layer loop)
            _wp_i32 = write_positions_i32 if write_positions_i32 is not None else write_positions.to(torch.int32)
            write_kv_to_blocks(
                layer_idx, k_store, v_store,
                kv_cache.key_cache, kv_cache.val_cache,
                tok2seq, _wp_i32,
                block_tables, kv_cache.block_size,
            )

        # Attention: FA3 (fastest) > FlashInfer CG wrapper > eager fallback
        if fa3_decode_meta is not None:
            # FA3 paged fp8 decode — 26× faster plan + ~1.08× faster kernel
            cu_q, q_ds, k_ds, v_ds, sched, max_sl_k = fa3_decode_meta
            attn_out = fa3_paged_decode_fp8(
                q, kv_cache.key_cache[layer_idx], kv_cache.val_cache[layer_idx],
                block_tables, cu_q, context_lens_after,
                q_ds, k_ds, v_ds, sched, 1.0 / (self.head_dim ** 0.5), max_sl_k,
            )
        elif fi_cg_wrapper is not None:
            attn_out = fi_cg_wrapper.run(
                q, (kv_cache.key_cache[layer_idx], kv_cache.val_cache[layer_idx])
            )
        else:
            attn_out = paged_flash_attn_decode(
                q,
                kv_cache.key_cache[layer_idx],
                kv_cache.val_cache[layer_idx],
                block_tables,
                context_lens_after,
                kv_group_size=self.kv_group_size,
                block_size=kv_cache.block_size,
            )  # [B, H_q, D]

        attn_out_2d = attn_out.contiguous().view(B, self.num_attention_heads * self.head_dim)
        if self.is_fp8:
            # iter109: pre-quantize attention output with Triton kernel, then use
            # fp8_linear_preq_dg (1 DeepGEMM call) instead of fp8_linear (vLLM CUDA
            # per_token_group_quant + DeepGEMM = 2 kernels, where the CUDA quant kernel
            # takes ~9 µs/layer at T=88).  The Triton kernel uses the decode-optimised
            # grid=(K//128, T) for better occupancy at small T.
            if _DG_SUPPORTED and self.o_proj_dg_scale is not None:
                _o_q, _o_sc = per_token_quant_fp8_e8m0_decode(attn_out_2d)
                attn_out = fp8_linear_preq_dg(_o_q, _o_sc, self.o_proj_weight, self.o_proj_dg_scale)
                del _o_q, _o_sc
            else:
                attn_out = fp8_linear(attn_out_2d, self.o_proj_weight, self.o_proj_scale_inv,
                                      _dg_scale=self.o_proj_dg_scale)
        else:
            attn_out = F.linear(attn_out_2d, self.o_proj_weight)
        # Fused add-residual + RMSNorm + fp8 quant: saves 1 kernel launch/layer.
        _fused_arn = self.is_fp8 and _FUSED_ARN and _DG_SUPPORTED and self.gate_up_dg_scale is not None
        if _fused_arn:
            # Adds residual in-place, computes RMSNorm, quantizes to fp8 E8M0.
            _gate_q, _gate_sc = add_rms_norm_quant_fp8(attn_out, residual, self.post_attn_layernorm_weight, self.rms_norm_eps)
            # residual now holds (residual + attn_out) for the final return.
        elif _FUSED_ARN:
            _vllm_fused_add_rms_norm(attn_out, residual, self.post_attn_layernorm_weight, self.rms_norm_eps)
            hidden = attn_out   # normed; residual = post-attn unnormed (for final add)
        else:
            hidden = residual + attn_out
            residual = hidden
            hidden = rmsnorm(hidden, self.post_attn_layernorm_weight, self.rms_norm_eps)
        if self.is_fp8:
            if _fused_arn:
                gate_up = fp8_linear_preq_dg(_gate_q, _gate_sc, self.gate_up_weight, self.gate_up_dg_scale)
                del _gate_q, _gate_sc
            else:
                gate_up = fp8_linear(hidden, self.gate_up_weight, self.gate_up_scale_inv,
                                     _dg_scale=self.gate_up_dg_scale)
            # iter102: fuse silu_mul + fp8 quant for down_proj (decode-optimised grid)
            if _DG_SUPPORTED and self.down_proj_dg_scale is not None:
                _act_q, _act_sc = silu_mul_quant_fp8_decode(gate_up, use_e8m0=_DG_E8M0)
                hidden = fp8_linear_preq_dg(_act_q, _act_sc, self.down_proj_weight, self.down_proj_dg_scale)
                del _act_q, _act_sc
            else:
                hidden = fp8_linear(silu_mul_fused(gate_up), self.down_proj_weight, self.down_proj_scale_inv,
                                    _dg_scale=self.down_proj_dg_scale)
        else:
            gate_up = F.linear(hidden, self.gate_up_weight)
            gate, up = gate_up.chunk(2, dim=-1)
            hidden = F.linear(silu_mul(gate, up), self.down_proj_weight)
        # iter88: defer residual add to next layer's input norm (fused there).
        return residual, hidden


# ── paged model ────────────────────────────────────────────────────────────────

class QwenPagedModel(QwenModel):
    """Qwen3 model with paged KV cache and flash attention.

    Reuses all weight loading from QwenModel.  The forward path is
    replaced by forward_paged(), which handles mixed prefill+decode steps.
    """

    def __init__(
        self,
        config: dict,
        dtype: torch.dtype,
        device: str,
        max_seq_len: int,
    ) -> None:
        super().__init__(config, dtype, device, max_seq_len)
        # Replace standard layers with paged variants
        self.layers = [
            QwenPagedTransformerBlock(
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

    def load_weights(self, weights: dict) -> None:
        """Load weights then fuse QKV and gate/up projections."""
        super().load_weights(weights)
        self._fuse_weights()
        self._precompute_rope_tables()

    def _precompute_rope_tables(self) -> None:
        """Precompute cos/sin RoPE tables once at load time.

        Eliminates tl.exp + tl.cos + tl.sin transcendentals from every
        RoPE kernel call. Tables are [max_seq_len, head_dim//2] bf16,
        ~4 MB each — negligible VRAM cost.
        CUDA-graph-safe: tables are static GPU tensors.
        """
        layer0 = self.layers[0]
        device = layer0.o_proj_weight.device
        theta = float(layer0.rope_theta)
        head_dim = layer0.head_dim
        half_dim = head_dim // 2

        inv_freq = 1.0 / (theta ** (
            torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim
        ))  # [half_dim]
        positions = torch.arange(self.max_seq_len, dtype=torch.float32, device=device)
        angles = torch.outer(positions, inv_freq)  # [max_seq_len, half_dim]

        self._rope_cos_table = angles.cos().to(torch.bfloat16).contiguous()
        self._rope_sin_table = angles.sin().to(torch.bfloat16).contiguous()
        # Concatenated [max_seq_len, head_dim] cache for fused_qk_norm_rope:
        # first half = cos values, second half = sin values.
        self._rope_cos_sin_cache = torch.cat(
            [self._rope_cos_table, self._rope_sin_table], dim=-1
        ).contiguous()

    def _fuse_weights(self) -> None:
        """Concatenate per-layer projection weights for fewer GEMM calls.

        QKV: q_proj + k_proj + v_proj  → one [out, hidden] matrix
        Gate/Up: gate_proj + up_proj   → one [2*ff, hidden] matrix

        Fuses matching scale_inv tensors for fp8 checkpoints.
        Frees the original tensors to avoid doubling memory.
        """
        for layer in self.layers:
            # Fuse Q, K, V → single GEMM: hidden → [H_q*D + 2*H_kv*D]
            layer.qkv_weight = torch.cat(
                [layer.q_proj_weight, layer.k_proj_weight, layer.v_proj_weight], dim=0
            ).contiguous()

            # Fuse gate + up → single GEMM: hidden → [2 * intermediate_size]
            layer.gate_up_weight = torch.cat(
                [layer.gate_proj_weight, layer.up_proj_weight], dim=0
            ).contiguous()

            # FP8: fuse matching scale_inv tensors along the output-block (dim 0) axis.
            # For Qwen3-8B:
            #   qkv_scale_inv:    [32+8+8, 32] = [48, 32]  (q=32, k=8, v=8 rows of 128)
            #   gate_up_scale_inv:[96+96, 32]  = [192, 32]
            if layer.is_fp8:
                layer.qkv_scale_inv = torch.cat(
                    [layer.q_proj_scale_inv, layer.k_proj_scale_inv, layer.v_proj_scale_inv],
                    dim=0,
                ).contiguous()
                layer.gate_up_scale_inv = torch.cat(
                    [layer.gate_proj_scale_inv, layer.up_proj_scale_inv],
                    dim=0,
                ).contiguous()
                del layer.q_proj_scale_inv, layer.k_proj_scale_inv, layer.v_proj_scale_inv
                del layer.gate_proj_scale_inv, layer.up_proj_scale_inv

                # DeepGEMM post-processing: re-quantise to E8M0 (in-place) and build
                # TMA-aligned scale tensors for the decode GEMM path.
                # After this: layer.*_scale_inv holds E8M0 float32 values — still
                # valid for CUTLASS (used in the prefill weight-slice path).
                if _DG_SUPPORTED:
                    _, layer.qkv_dg_scale      = prepare_weights_for_deepgemm(layer.qkv_weight,       layer.qkv_scale_inv)
                    _, layer.o_proj_dg_scale   = prepare_weights_for_deepgemm(layer.o_proj_weight,    layer.o_proj_scale_inv)
                    _, layer.gate_up_dg_scale  = prepare_weights_for_deepgemm(layer.gate_up_weight,   layer.gate_up_scale_inv)
                    _, layer.down_proj_dg_scale = prepare_weights_for_deepgemm(layer.down_proj_weight, layer.down_proj_scale_inv)
                else:
                    layer.qkv_dg_scale = layer.o_proj_dg_scale = None
                    layer.gate_up_dg_scale = layer.down_proj_dg_scale = None

            # Free originals — paged forward paths use only the fused weights
            layer.q_proj_weight    = None
            layer.k_proj_weight    = None
            layer.v_proj_weight    = None
            layer.gate_proj_weight = None
            layer.up_proj_weight   = None

        # Quantize lm_head.weight to fp8 for fp8 checkpoints.
        # lm_head is bf16 in Qwen3-8B-FP8 (not pre-quantized); quantizing it halves
        # the weight-read bandwidth for the largest GEMM in every decode step:
        #   [151936, 4096] bf16 = 1.19 GB → fp8 = 594 MB per step → ~0.86% speedup.
        # Block-wise quantization: 128×128 blocks → [N//128, K//128] float32 scales.
        # iter91: Pad lm_head from N=151936 to N=152064 (next multiple of 256) to
        # enable DeepGEMM instead of CUTLASS.  152064 = 594×256 = 1188×128.
        # Extra 128 rows are zero-padded; logits sliced to [:, :vocab_size] in forward.
        is_fp8_ckpt = getattr(self.layers[0], 'is_fp8', False)
        if is_fp8_ckpt and self.lm_head_weight is not None:
            w = self.lm_head_weight  # [V, H] bf16
            N_orig, K = w.shape      # 151936, 4096 for Qwen3-8B
            self._lm_head_vocab_size = N_orig
            # Pad N to next multiple of 256 for DeepGEMM alignment.
            N_pad = ((N_orig + 255) // 256) * 256  # 152064
            if N_pad != N_orig:
                w = torch.cat([w, torch.zeros(N_pad - N_orig, K, dtype=w.dtype, device=w.device)], dim=0)
            N = N_pad
            Nb, Kb = N // 128, K // 128
            w_f = w.float()          # promote to fp32 for precision
            w_blocks = w_f.reshape(Nb, 128, Kb, 128)
            absmax = w_blocks.abs().amax(dim=(1, 3))  # [Nb, Kb]
            scale_inv = (absmax + 1e-12) / 448.0      # fp8_e4m3fn max = 448
            scale_bc = scale_inv[:, None, :, None]     # broadcast over block dims
            self.lm_head_weight = (
                (w_blocks / scale_bc).clamp(-448.0, 448.0)
                .reshape(N, K)
                .to(torch.float8_e4m3fn)
            )
            self.lm_head_scale_inv = scale_inv.contiguous()
            del w_f, w_blocks, absmax, scale_bc
            # DeepGEMM: N=152064 is divisible by 256.  Prepare E8M0 scales.
            _, self.lm_head_dg_scale = prepare_weights_for_deepgemm(
                self.lm_head_weight, self.lm_head_scale_inv
            )
        else:
            self._lm_head_vocab_size = self.lm_head_weight.shape[0] if self.lm_head_weight is not None else 0
            self.lm_head_scale_inv = None
            self.lm_head_dg_scale = None

        # Force Python GC + CUDA allocator flush so freed tensors
        # are returned to the pool before KV cache sizing
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def forward_paged(
        self,
        token_ids: torch.Tensor,    # [total_tokens] int64
        positions: torch.Tensor,    # [total_tokens] int64
        kv_cache: PagedKVCache,
        meta: SequenceMetadata,
        return_all_logits: bool = False,
    ) -> torch.Tensor:              # [n_seqs, vocab_size] or [total_tokens, vocab_size]
        """Mixed-batch forward pass (prefill + decode interleaved).

        Returns logits at the output position of each sequence:
        - Last prefill token for each prefill sequence
        - Single decode token for each decode sequence

        If return_all_logits=True, returns logits for ALL input tokens
        (used by speculative decode verification).
        """
        device = token_ids.device

        # Embedding lookup: [total_tokens] → [total_tokens, hidden_size]
        hidden = F.embedding(token_ids, self.embed_weight)

        # Precompute decode context lengths after writing (shared across all layers)
        if meta.n_decode > 0:
            context_lens_after = (
                torch.tensor(meta.decode_context_lens, dtype=torch.int32, device=device) + 1
            )
        else:
            context_lens_after = None

        # Precompute prefill cu_seqlens ONCE using CPU arithmetic — avoids
        # GPU-scalar reads inside per-layer loops (which would sync CPU/GPU each iter)
        if meta.n_prefill > 0:
            q_lens_list  = meta.prefill_query_lens
            ctx_lens_list = meta.prefill_context_lens
            kv_lens_list  = [c + q for c, q in zip(ctx_lens_list, q_lens_list)]
            cum_q = [0]; cum_kv = [0]
            for ql, kvl in zip(q_lens_list, kv_lens_list):
                cum_q.append(cum_q[-1] + ql)
                cum_kv.append(cum_kv[-1] + kvl)
            pf_cu_q    = torch.tensor(cum_q,        dtype=torch.int32, device=device)
            pf_cu_kv   = torch.tensor(cum_kv,       dtype=torch.int32, device=device)
            pf_ctx_off = torch.tensor(ctx_lens_list, dtype=torch.int32, device=device)
            pf_max_q   = max(q_lens_list)
            pf_all_fresh = all(c == 0 for c in ctx_lens_list)
        else:
            pf_cu_q = pf_cu_kv = pf_ctx_off = None
            pf_max_q = 0; pf_all_fresh = True

        # FA3 eager decode for mixed prefill+decode steps (iter82).
        # When FA3 is available and KV is fp8, use FA3 for decode attention in
        # forward_paged (eager path) instead of FlashInfer.  This saves:
        #   - FlashInfer plan() overhead: 0.247ms → FA3 meta 0.009ms (26× faster)
        #   - FA3 kernel is ~8% faster than FlashInfer for paged fp8 decode
        # Build transient FA3 meta tensors for the decode portion of the mixed batch.
        # iter83: Cache static FA3 decode tensors (_cu_q, descale ones) on model
        # to avoid per-step GPU allocations.
        fa3_eager_decode_meta = None
        fi_wrapper = getattr(self, '_fi_wrapper', None)
        fi_planned = False
        if meta.n_decode > 0 and context_lens_after is not None:
            _kv_is_fp8 = (kv_cache.key_cache.dtype == torch.float8_e4m3fn)
            if _kv_is_fp8 and _FA3_DECODE_AVAILABLE:
                # Build lightweight FA3 meta for eager decode (not CUDA-graph-bound).
                # iter83: Cache cu_q and descale-ones tensors to avoid per-step alloc.
                # iter129: also cache scheduler metadata (invariant to cache_seqlens,
                # depends only on B_dec) + use num_splits=1 to match CUDA graph path.
                _B_dec = meta.n_decode
                _max_sl_k = self.max_seq_len
                _cached = getattr(self, '_fa3_eager_cache', None)
                if _cached is not None and _cached[0] == _B_dec:
                    _cu_q, _q_ds, _sched = _cached[1], _cached[2], _cached[3]
                else:
                    _cu_q = torch.arange(_B_dec + 1, dtype=torch.int32, device=device)
                    _q_ds = torch.ones(_B_dec, self.num_kv_heads, dtype=torch.float32, device=device)
                    _sched = _fa3_get_scheduler_meta(
                        batch_size=_B_dec,
                        max_seqlen_q=1,
                        max_seqlen_k=_max_sl_k,
                        num_heads_q=self.num_attention_heads,
                        num_heads_kv=self.num_kv_heads,
                        headdim=self.head_dim,
                        cache_seqlens=_cu_q[:_B_dec].contiguous(),
                        qkv_dtype=torch.float8_e4m3fn,
                        page_size=kv_cache.block_size,
                        causal=False,
                        num_splits=1,
                    )
                    self._fa3_eager_cache = (_B_dec, _cu_q, _q_ds, _sched)
                _k_ds = _q_ds
                _v_ds = _q_ds
                fa3_eager_decode_meta = (_cu_q, _q_ds, _k_ds, _v_ds, _sched, _max_sl_k)
            else:
                # Fallback: FlashInfer plan ONCE before the layer loop
                if fi_wrapper is not None:
                    fi_planned = plan_flashinfer_decode(
                        fi_wrapper,
                        meta.block_tables[meta.n_prefill:],
                        context_lens_after,
                        kv_group_size=self.num_attention_heads // self.num_kv_heads,
                        block_size=kv_cache.block_size,
                        head_dim=self.head_dim,
                        H_q=self.num_attention_heads,
                        H_kv=self.num_kv_heads,
                        scale=1.0 / (self.head_dim ** 0.5),
                        dtype=hidden.dtype,
                        kv_dtype=kv_cache.key_cache.dtype,
                    )

        # Pass fi_wrapper to each layer; None means fall back to split-K
        active_fi = fi_wrapper if fi_planned else None

        # Precomputed RoPE tables (set at load time)
        rope_cos = getattr(self, '_rope_cos_table', None)
        rope_sin = getattr(self, '_rope_sin_table', None)
        rope_cos_sin = getattr(self, '_rope_cos_sin_cache', None)

        # Plan FlashInfer paged prefill ONCE before layer loop (plan reads from paged blocks).
        # For fp8 KV: plan_flashinfer_prefill passes use_fp16_qk_reduction=True which
        # selects the non-SM90 kernel (f16qk_True), avoiding FlashInfer 0.5.3's SM90
        # fp8 epilogue bug (SM90_U32x4_STSM_N layout incompatible with fp8 output).
        pf_fi_wrapper = getattr(self, '_fi_prefill_wrapper', None)
        pf_fi_planned = False
        if pf_fi_wrapper is not None and meta.n_prefill > 0 and kv_cache.key_cache.dtype != torch.float8_e4m3fn:
            pf_qo_ind, pf_kv_ind, pf_kv_idx, pf_last_pg = _build_prefill_csr(
                meta.block_tables[:meta.n_prefill],
                meta.prefill_query_lens,
                meta.prefill_context_lens,
                kv_cache.block_size,
                device,
            )
            pf_fi_planned = plan_flashinfer_prefill(
                pf_fi_wrapper,
                pf_qo_ind, pf_kv_ind, pf_kv_idx, pf_last_pg,
                H_q=self.num_attention_heads,
                H_kv=self.num_kv_heads,
                head_dim=self.head_dim,
                block_size=kv_cache.block_size,
                scale=1.0 / (self.head_dim ** 0.5),
                dtype=hidden.dtype,
                kv_dtype=kv_cache.key_cache.dtype,
            )
        active_pf_fi = pf_fi_wrapper if pf_fi_planned else None

        # FA3 paged fp8 prefill — 3.35× faster than FlashInfer paged fp8 (HND).
        # Requires NHD KV cache layout (already in use) and fp8 KV dtype.
        fa3_prefill_meta = None
        if (meta.n_prefill > 0
                and kv_cache.key_cache.dtype == torch.float8_e4m3fn):
            seqused_k_fa3 = torch.tensor(kv_lens_list, dtype=torch.int32, device=device)
            max_kv_fa3    = max(kv_lens_list)
            fa3_prefill_meta = (
                meta.block_tables[:meta.n_prefill],  # [n_prefill, max_blks] int32
                pf_cu_q,          # [n_prefill+1] int32 cumulative query lengths
                seqused_k_fa3,    # [n_prefill] int32 total KV length per seq
                pf_max_q,         # int
                max_kv_fa3,       # int
            )
            active_pf_fi = None   # FA3 supersedes FlashInfer prefill for fp8 KV

        # iter88: layers return (residual, mlp_out) separately; the add is fused
        # into the next layer's input norm, saving 1 kernel launch per layer.
        prev_mlp_out = None
        for layer_idx, layer in enumerate(self.layers):
            residual, mlp_out = layer.forward_paged(
                hidden, positions, kv_cache, meta, layer_idx, context_lens_after,
                pf_cu_q, pf_cu_kv, pf_ctx_off, pf_max_q, pf_all_fresh,
                fi_wrapper=active_fi,
                fi_prefill_wrapper=active_pf_fi,
                fa3_prefill_meta=fa3_prefill_meta,
                fa3_eager_decode_meta=fa3_eager_decode_meta,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                rope_cos_sin=rope_cos_sin,
                prev_mlp_out=prev_mlp_out,
            )
            hidden = residual
            prev_mlp_out = mlp_out

        # Final norm: fuse last layer's deferred add.
        if _FUSED_ARN:
            _vllm_fused_add_rms_norm(prev_mlp_out, hidden, self.final_norm_weight, self.rms_norm_eps)
            hidden = prev_mlp_out  # holds normed result
        else:
            hidden = hidden + prev_mlp_out
            hidden = rmsnorm(hidden, self.final_norm_weight, self.rms_norm_eps)

        # Speculative decode: return logits for ALL tokens (skip output-position extraction)
        if return_all_logits:
            if self.lm_head_scale_inv is not None:
                logits = fp8_linear(hidden, self.lm_head_weight, self.lm_head_scale_inv,
                                    _dg_scale=self.lm_head_dg_scale)
                return logits[:, :self._lm_head_vocab_size]
            return F.linear(hidden, self.lm_head_weight)

        # Collect output positions: last token of last-chunk prefill seqs + decode tokens
        out_indices = []
        offset = 0
        is_last = meta.prefill_is_last_chunk  # None → treat all as last chunk
        for i, ql in enumerate(meta.prefill_query_lens):
            if is_last is None or is_last[i]:
                out_indices.append(offset + ql - 1)
            offset += ql
        n_pt = meta.n_prefill_tokens
        for j in range(meta.n_decode):
            out_indices.append(n_pt + j)

        # [n_seqs, hidden_size] → [n_seqs, vocab_size]
        out_hidden = hidden[out_indices]
        if self.lm_head_scale_inv is not None:
            logits = fp8_linear(out_hidden, self.lm_head_weight, self.lm_head_scale_inv,
                                _dg_scale=self.lm_head_dg_scale)
            logits = logits[:, :self._lm_head_vocab_size]
        else:
            logits = F.linear(out_hidden, self.lm_head_weight)

        return logits

    def forward_decode_only(
        self,
        token_ids: torch.Tensor,           # [B] int64 — static GPU tensor
        write_positions: torch.Tensor,      # [B] int64 — static GPU tensor
        context_lens_after: torch.Tensor,   # [B] int32 — static GPU tensor
        block_tables: torch.Tensor,         # [B, max_blocks] int32 — static GPU tensor
        tok2seq: torch.Tensor,              # [B] int32 — static, = arange(B)
        kv_cache: PagedKVCache,
    ) -> torch.Tensor:                      # [B, vocab_size]
        """CUDA-graph-capturable decode-only forward pass.

        NOTE: Only supported at the fixed batch size for which the graph was
        captured.  All inputs must be pre-allocated static GPU tensors updated
        via .copy_() before each graph replay.  Fall back to forward_paged()
        for any step that is not pure decode or has a different batch size.
        """
        hidden = F.embedding(token_ids, self.embed_weight)  # [B, hidden_size]

        # Pass the pre-planned CG FlashInfer wrapper (set by runtime before graph capture)
        fi_cg = getattr(self, '_fi_cg_wrapper', None)
        # FA3 decode meta (6-tuple); if set, FA3 is used instead of FlashInfer
        fa3_meta = getattr(self, '_fa3_decode_meta', None)

        # Precomputed RoPE tables (set at load time)
        rope_cos = getattr(self, '_rope_cos_table', None)
        rope_sin = getattr(self, '_rope_sin_table', None)
        rope_cos_sin = getattr(self, '_rope_cos_sin_cache', None)

        # iter77: pre-cast write_positions to int32 ONCE before the 36-layer loop.
        # Without this, .to(torch.int32) runs inside each layer's write_kv_to_blocks,
        # producing 36 identical cast kernels in the CUDA graph (35 redundant).
        write_positions_i32 = write_positions.to(torch.int32)

        # iter88: layers return (residual, mlp_out) separately.
        prev_mlp_out = None
        for layer_idx, layer in enumerate(self.layers):
            residual, mlp_out = layer.forward_decode_only(
                hidden, write_positions, context_lens_after,
                block_tables, tok2seq, kv_cache, layer_idx,
                fi_cg_wrapper=fi_cg,
                fa3_decode_meta=fa3_meta,
                rope_cos=rope_cos,
                rope_sin=rope_sin,
                rope_cos_sin=rope_cos_sin,
                write_positions_i32=write_positions_i32,
                prev_mlp_out=prev_mlp_out,
            )
            hidden = residual
            prev_mlp_out = mlp_out

        # Final norm: fuse last layer's deferred add.
        # iter104: fuse add + RMSNorm + fp8 quant for lm_head GEMM (decode path).
        # Replaces _vllm_fused_add_rms_norm (add+norm → bf16) + fp8_linear (quant+GEMM)
        # with add_rms_norm_quant_fp8 (add+norm+quant → fp8) + fp8_linear_preq_dg (GEMM).
        # Saves 1 kernel per decode step in CUDA graph.
        if self.lm_head_dg_scale is not None and _DG_SUPPORTED:
            _h_q, _h_sc = add_rms_norm_quant_fp8(
                prev_mlp_out, hidden, self.final_norm_weight, self.rms_norm_eps)
            logits = fp8_linear_preq_dg(_h_q, _h_sc, self.lm_head_weight, self.lm_head_dg_scale)
            return logits[:, :self._lm_head_vocab_size]
        if _FUSED_ARN:
            _vllm_fused_add_rms_norm(prev_mlp_out, hidden, self.final_norm_weight, self.rms_norm_eps)
            hidden = prev_mlp_out
        else:
            hidden = hidden + prev_mlp_out
            hidden = rmsnorm(hidden, self.final_norm_weight, self.rms_norm_eps)
        if self.lm_head_scale_inv is not None:
            logits = fp8_linear(hidden, self.lm_head_weight, self.lm_head_scale_inv,
                                _dg_scale=self.lm_head_dg_scale)
            return logits[:, :self._lm_head_vocab_size]
        return F.linear(hidden, self.lm_head_weight)  # [B, vocab_size]
