"""PagedRuntime: vLLM-equivalent Triton inference engine.

Uses:
- QwenPagedModel  (flash attention + flat token processing)
- PagedKVCache    (paged physical blocks, no per-slot waste)
- PagedScheduler  (iteration-level continuous batching, chunked prefill)

CUDA graph support: one graph is captured at `cuda_graph_batch_size` (default
32).  Steps where exactly that many sequences are decoding (and no prefill is
active) are replayed via the graph, eliminating kernel-launch overhead.  All
other steps run eagerly.  To support different batch sizes, change
`cuda_graph_batch_size` — only one fixed size is supported at a time.

Usage::

    from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig
    rt = PagedRuntime(PagedRuntimeConfig(model_id="Qwen/Qwen3-8B"))
    rt.load()
    print(rt.generate("Hello, world!", max_new_tokens=128))
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import gc

import torch
import torch.nn.functional as F

from inference.dtype_utils import resolve_dtype
from inference.kernels.flash_attn import (
    build_fa3_decode_meta_buf,
    build_flashinfer_cg_wrapper,
    build_flashinfer_prefill_wrapper,
    build_flashinfer_wrapper,
    plan_flashinfer_decode,
    _block_tables_to_csr,
)
from inference.kernels.paged_kv_cache import PagedKVCache
from inference.model_loader import load_model_config, load_tokenizer, load_weights
from inference.models.qwen_paged import QwenPagedModel, SequenceMetadata
from inference.paged_scheduler import PagedScheduler


def _needs_sampling(seq) -> bool:
    """Check if a sequence requires non-greedy sampling."""
    return seq.temperature > 0 or seq.top_p < 1.0 or seq.top_k > 0


def _sample_from_logits(logits_1d: torch.Tensor, temperature: float,
                        top_k: int, top_p: float) -> int:
    """Sample a token from 1-D logits with temperature, top-k, and top-p."""
    scaled = logits_1d / temperature
    if top_k > 0 and top_k < scaled.shape[0]:
        topk_vals, _ = torch.topk(scaled, top_k)
        scaled = torch.where(scaled >= topk_vals[-1], scaled,
                             torch.tensor(float("-inf"), device=scaled.device))
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumsum = torch.cumsum(probs, dim=-1)
        mask = (cumsum - probs) > top_p
        sorted_logits[mask] = float("-inf")
        scaled = torch.zeros_like(scaled).scatter_(0, sorted_idx, sorted_logits)
    return torch.multinomial(F.softmax(scaled, dim=-1), 1).item()


def _warmup_fp8_kernels(
    model: QwenPagedModel,
    batch_size: int,
    device: str,
    prefill_m: int = 0,
) -> None:
    """Warm up FP8 kernels before CUDA graph capture.

    Runs fp8_linear for each unique (N, K) weight shape at representative batch sizes.
    Ensures Triton autotune completes (so it doesn't pollute CUDA graph capture) and
    pre-allocates large activation buffers in the PyTorch allocator cache.

    prefill_m: Maximum M used in chunked-prefill forward passes
      (= min(max_prefill_tokens, max_concurrent_seqs * chunk_size)).
      Including it here pre-allocates the large gate_up buffer [prefill_m, 24576]
      (e.g. 2.06 GiB for prefill_m=45056) while ~8.5 GB CUDA is still free, so
      that contiguous block remains in cache and no OOM occurs during measurement.
    """
    from inference.kernels.fp8_gemm import fp8_linear

    layer0 = model.layers[0]
    # Representative weight/scale pairs covering all unique (N, K) shapes in Qwen3-8B:
    #   qkv:       [6144, 4096]   gate_up:   [24576, 4096]
    #   o_proj:    [4096, 4096]   down_proj: [4096, 12288]
    weight_scale_pairs = [
        (layer0.qkv_weight,       layer0.qkv_scale_inv),
        (layer0.o_proj_weight,    layer0.o_proj_scale_inv),
        (layer0.gate_up_weight,   layer0.gate_up_scale_inv),
        (layer0.down_proj_weight, layer0.down_proj_scale_inv),
    ]

    # One M per _pick_gemm_config bucket so each Triton binary is pre-compiled.
    # batch_size covers the CUDA-graph decode batch exactly.
    # prefill_m covers the maximum chunked-prefill M so the gate_up buffer
    # ([prefill_m, 24576]) is pre-allocated before measurement fragmentation.
    warmup_ms = sorted({1, 16, 32, 64, 128, batch_size} | ({prefill_m} if prefill_m > 0 else set()))
    # decode_ms: M values used at decode time (no prefill_m — lm_head output at
    # prefill_m is [45056, 152064] = 12.75 GiB, which would OOM; lm_head is
    # only called during the final decode step so batch_size suffices).
    decode_ms = sorted({1, 16, 32, 64, 128, batch_size})
    for M in warmup_ms:
        for w, w_scale in weight_scale_pairs:
            K = w.shape[1]
            x = torch.zeros(M, K, dtype=torch.bfloat16, device=device)
            fp8_linear(x, w, w_scale)
        torch.cuda.synchronize(device)
    # Warm up fp8 lm_head at decode M values only (shape [V, H] = [152064, 4096])
    lm_scale = getattr(model, 'lm_head_scale_inv', None)
    if lm_scale is not None:
        K_lm = model.lm_head_weight.shape[1]
        for M in decode_ms:
            x_lm = torch.zeros(M, K_lm, dtype=torch.bfloat16, device=device)
            fp8_linear(x_lm, model.lm_head_weight, lm_scale,
                       _dg_scale=getattr(model, 'lm_head_dg_scale', None))
        torch.cuda.synchronize(device)


@dataclass
class PagedRuntimeConfig:
    model_id: str
    device: str = "cuda"
    dtype: str = "auto"
    max_seq_len: int = 10240         # ISL_max 8192 + OSL_max 1024, rounded up to match vLLM max_model_len.
    block_size: int = 10240          # = max_seq_len → 1 block per sequence (0 paging overhead).
                                     # With block_size=128 each seq needed 80 scattered blocks;
                                     # FA3 decode did 80 page-table lookups/seq × 88 seqs/step.
                                     # block_size=max_model_len → 1 lookup/seq, fully contiguous
                                     # KV access within each sequence, eliminating all block-
                                     # transition penalties (row-buffer misses, TLB pressure).
                                     # Memory: identical total KV (same n_tokens, just reshaped).
                                     # Different from iter53 (256→128 -0.68%): iter53 still had
                                     # 40 blocks/seq (still scattered).  1 block/seq is a
                                     # qualitatively different regime — zero paging overhead.
    gpu_memory_utilization: float = 0.90
    chunk_size: int = 8192           # prefill tokens per sequence per step
                                     # iter51: 512→1024.  iter89: 1024→4096→8192.  Larger
                                     # chunks mean fewer mixed prefill+decode steps per new
                                     # seq (1 vs 8 at ISL=8192), so more decode steps run
                                     # via CUDA graphs instead of eager forward_paged.
    max_concurrent_seqs: int = 88    # fixed at 88 to match benchmark conc=88:
                                     # 440 % 88 == 0 → 5 clean waves, all CUDA-graph decode.
                                     # (89 was the KV-limited ceiling but 440 % 89 == 84 →
                                     # partial wave 5 ran eager FlashInfer instead of FA3 graph)
    cuda_graph_batch_size: int = 88  # matches benchmark conc=88 (vLLM --max-num-seqs 88)
    enable_prefix_cache: bool = True  # reuse KV for identical prefixes (production default)
    kv_dtype: str = "fp8"            # KV cache dtype: "fp16", "bf16", or "fp8"
                                     # fp8 halves attention bandwidth → ~2× decode attention
                                     # throughput on H100 (native fp8 tensor cores)
    max_prefill_tokens: int = 90112  # max total prefill tokens per forward pass
                                     # (= vLLM --max-num-batched-tokens).  Caps prefill
                                     # scratch memory: N seqs × chunk_size tokens.
                                     # 90112 = 88 seqs × 1024 tok → processes all 88 seqs
                                     # together each step (no mixed prefill+decode steps).
                                     # Peak activation held constant by chunked MLP path
                                     # (T > 20000 splits into 2 halves of 45056 each).
    multistep_decode_steps: int = 32 # K_max: max graph replays per CPU interaction.
                                     # iter124: 24→32 — further amortise CPU-GPU sync overhead.
                                     # At ISL=8192, decode step ~21ms, so 32 steps = ~672ms
                                     # between CPU syncs (vs 504ms at K=24). Reduces
                                     # mixed-step interruption frequency by 25%.
                                     # iter96: actual K = min(K_max, _min_remaining-1),
                                     # so multistep fires whenever ≥2 safe steps remain
                                     # (not just when >K_max).  Reduces single-step tail
                                     # from avg 7.5 to 1 step per completion event.
                                     # FA3 sched_meta updated once per batch (not per step)
                                     # since block_size=10240 means no block boundaries.
                                     # Guard: falls back to single-step only for the final
                                     # step before each sequence completes.
    continuous_batching: bool = True # When True, sequences are admitted to free graph slots
                                     # as soon as prior occupants finish, without waiting for
                                     # a full wave to clear.  The CUDA graph is always run at
                                     # the full cuda_graph_batch_size (B=88) by padding empty
                                     # slots with dummy tokens/blocks whose output is discarded.
                                     # Enables non-uniform OSL workloads at the cost of the
                                     # K-step multistep optimisation (single-step only).
                                     # Set False to restore the original wave-batching mode.
    spec_decode: bool = True         # Enable bigram speculative decode.  When True and the
                                     # bigram table has ≥500 observations, the CB decode path
                                     # drafts up to K=5 tokens per sequence (variable per-seq
                                     # K_i capped at remaining-1) and verifies in one eager
                                     # forward pass.  Always active — no all-or-nothing guard.
                                     # Set False to disable for ablation / fair comparison.


class PagedRuntime:
    """Continuous-batching inference runtime with paged KV cache and CUDA graphs.

    Step-level API::

        rt.submit("prompt", max_new_tokens=128)
        results = rt.step()

    High-level API::

        text = rt.generate("prompt", max_new_tokens=128)
    """

    def __init__(self, config: PagedRuntimeConfig) -> None:
        self.config = config
        self.tokenizer = None
        self.model: Optional[QwenPagedModel] = None
        self.kv_cache: Optional[PagedKVCache] = None
        self.scheduler: Optional[PagedScheduler] = None
        self._loaded = False

        # CUDA graph state
        self._graph: Optional[torch.cuda.CUDAGraph] = None
        self._graph_static_tids: Optional[torch.Tensor] = None
        self._graph_static_pos: Optional[torch.Tensor] = None
        self._graph_static_ctx: Optional[torch.Tensor] = None
        self._graph_static_bt: Optional[torch.Tensor] = None
        self._graph_static_tok2seq: Optional[torch.Tensor] = None
        self._graph_static_out: Optional[torch.Tensor] = None
        self._graph_max_blocks: int = 0

        # Multi-size graph sweep for CB (populated by _capture_cuda_graphs)
        # Each entry: (CUDAGraph, s_tids, s_pos, s_ctx, s_bt, s_tok2seq, s_out)
        self._graphs: dict = {}
        self._graph_sizes: list = []           # sorted list of captured batch sizes
        self._fa3_decode_meta_dict: dict = {}  # {batch_size: fa3_meta_6tuple}

        # Multi-step decode state (set by _capture_cuda_graph)
        self._ms_K: int = 1                              # graph replays per CPU interaction
        self._ms_tids_history: Optional[torch.Tensor] = None  # [K, B] int64

        # FA3 decode meta buffers (preferred over FlashInfer when available)
        # 6-tuple: (cu_seqlens_q, q_descale, k_descale, v_descale, sched_meta_buf, max_seqlen_k)
        self._fa3_decode_meta = None

        # FlashInfer CUDA-graph wrapper + static CSR buffers (fallback when FA3 unavailable)
        self._fi_cg_wrapper = None
        self._fi_s_indptr:  Optional[torch.Tensor] = None
        self._fi_s_indices: Optional[torch.Tensor] = None
        self._fi_s_last_pg: Optional[torch.Tensor] = None

        # Per-step tensor caches for pure decode phases.
        # All of these are constant or trivially incrementable during decode —
        # recreating them from scratch via torch.tensor() every step wastes
        # ~0.18ms/step × 10,230 steps ≈ 1.8s per benchmark run.
        self._csr_cached_n_idx: int = 0     # n_idx from last CSR build
        self._csr_cache_valid:  bool = False # False → force rebuild on next step

        # Persistent decode-step tensors (pre-allocated, updated in-place)
        self._static_ctx_before:  Optional[torch.Tensor] = None  # [B] int32
        self._static_positions:   Optional[torch.Tensor] = None  # [B] int64
        self._static_token_ids:   Optional[torch.Tensor] = None  # [B] int64

        # Continuous-batching slot state (initialised in load() after graph capture)
        # Tracks which seq_ids are currently alive for slot counting / release.
        # _run_decode_cb packs active seqs into 0..N-1 each step — no fixed slot mapping.
        self._cb_slot_seq: Optional[list] = None   # [B] int; not None = CB initialised

        # CB block-table copy cache: avoid re-copying unchanged block tables every step.
        # Block tables are constant except (a) on first appearance of a seq, (b) when
        # the packed position changes (seq set or B_prime changed), or (c) when ctx
        # crosses a block boundary (new physical block allocated: ctx % block_size == 0).
        # iter66: use scheduler._decoding_version (O(1) int compare) instead of building
        # a tuple(seq_ids) and comparing tuples (O(N)) to detect composition changes.
        self._last_cb_version: int = -1    # scheduler._decoding_version from previous step
        self._last_cb_b_prime: int = 0     # B_prime used in previous step
        self._cb_stable: bool = False      # True once first composition-change step has run;
                                           # guards the stable-path shortcut in _run_decode_cb.
                                           # iter68: replaces _cb_ctxs list — ctxs is never used
                                           # on stable steps (GPU handles increment via add_()),
                                           # so maintaining a Python list copy is pure waste.
        # iter67: cache decode_seqs list in step() fast path — avoids list(dict.values())
        # rebuild (~2-3µs) on every stable decode step.
        self._cached_decode_seqs: list = []
        self._cached_decode_version: int = -1  # _decoding_version when cache was built

        # Speculative decode: bigram draft table
        # Maps prev_token → {next_token: count} during collection,
        # then flattened to prev_token → best_next_token for fast lookup.
        self._bigram_counts: dict = {}        # prev_tok → {next_tok: count}
        self._bigram_best: dict = {}          # prev_tok → best_next_tok (argmax of counts)
        self._bigram_ready: bool = False      # True once enough observations collected
        self._bigram_observations: int = 0    # total transitions observed
        self._spec_K: int = 9                 # number of draft tokens per sequence
                                              # iter80: K=3→5, iter81: K=5→7.  With the
                                              # all-or-nothing guard removed, higher K adds
                                              # marginal accepted tokens without the old
                                              # penalty of disabling spec decode entirely.
                                              # At ~50% bigram accuracy, E[accepted] goes from
                                              # 1.97 (K=5) to 1.99 (K=7).

    # ── loading ────────────────────────────────────────────────────────────────

    def load(self) -> None:
        """Load model weights, allocate paged KV cache, capture CUDA graph."""
        cfg = self.config
        model_config = load_model_config(cfg.model_id)
        dtype = resolve_dtype(
            requested=cfg.dtype, model_config=model_config, device=cfg.device
        )
        self.tokenizer = load_tokenizer(cfg.model_id)

        # Resolve KV cache dtype.  fp8 (E4M3) halves HBM bandwidth for attention,
        # roughly doubling decode attention throughput on H100.
        _kv_dtype_map = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp8":  torch.float8_e4m3fn,
        }
        if cfg.kv_dtype not in _kv_dtype_map:
            raise ValueError(f"kv_dtype must be one of {list(_kv_dtype_map)}, got {cfg.kv_dtype!r}")
        self._kv_dtype: torch.dtype = _kv_dtype_map[cfg.kv_dtype]

        self.model = QwenPagedModel(
            config=model_config,
            dtype=dtype,
            device=cfg.device,
            max_seq_len=cfg.max_seq_len,
        )
        weights = load_weights(cfg.model_id, dtype=dtype, device=cfg.device)
        self.model.load_weights(weights)
        # Drop the weights dict so _fuse_weights can reclaim the original tensors
        del weights
        gc.collect()
        torch.cuda.empty_cache()

        self.kv_cache = self._allocate_kv_cache(model_config, dtype, self._kv_dtype)

        # Clip cuda_graph_batch_size and max_concurrent_seqs to what can actually
        # fit in the KV block pool.  Each sequence reserves up to
        # ceil(max_seq_len / block_size) blocks (worst-case allocation for a full
        # max_seq_len sequence).  We subtract 1 for the dummy block reserved by
        # the CUDA-graph capture path.
        #
        # Without this guard, at large ISL+OSL the scheduler admits fewer sequences
        # than cuda_graph_batch_size (because it correctly detects "no free blocks"),
        # so B_decode never reaches cuda_graph_batch_size, the CUDA graph is NEVER
        # replayed, and ALL decode steps run through eager forward_paged — which
        # can crash when block tables are sized for the smaller admitted batch.
        _blocks_per_seq = (cfg.max_seq_len + cfg.block_size - 1) // cfg.block_size
        _max_safe_conc = (self.kv_cache.total_blocks - 1) // _blocks_per_seq
        if cfg.cuda_graph_batch_size > _max_safe_conc:
            cfg.cuda_graph_batch_size = _max_safe_conc
        if cfg.max_concurrent_seqs == 0 or cfg.max_concurrent_seqs > _max_safe_conc:
            cfg.max_concurrent_seqs = _max_safe_conc

        self.scheduler = PagedScheduler(
            self.kv_cache,
            device=cfg.device,
            chunk_size=cfg.chunk_size,
            max_concurrent_seqs=cfg.max_concurrent_seqs,
            max_prefill_tokens=cfg.max_prefill_tokens,
            enable_prefix_cache=cfg.enable_prefix_cache,
        )

        # FlashInfer eager wrapper (used during prefill-mixed steps)
        self.model._fi_wrapper = build_flashinfer_wrapper(cfg.device)

        # FlashInfer paged prefill wrapper — eliminates gather+cat in chunked prefill
        self.model._fi_prefill_wrapper = build_flashinfer_prefill_wrapper(cfg.device)

        # Decode attention backend for CUDA-graph path:
        # Prefer FA3 (get_scheduler_metadata, 26× faster than FlashInfer plan()).
        # Fall back to FlashInfer CG wrapper if FA3 is unavailable.
        B = cfg.cuda_graph_batch_size
        max_blocks = (cfg.max_seq_len + cfg.block_size - 1) // cfg.block_size
        _model_cfg_for_attn = load_model_config(cfg.model_id)
        _H_kv_for_attn = _model_cfg_for_attn.get(
            "num_key_value_heads", _model_cfg_for_attn["num_attention_heads"]
        )
        # FA3 decode only works with fp8 KV cache (Q is also cast to fp8 inside the kernel)
        _use_fa3_decode = (self._kv_dtype == torch.float8_e4m3fn)
        _H_q_for_attn = _model_cfg_for_attn["num_attention_heads"]
        _D_for_attn = _model_cfg_for_attn.get("head_dim",
            _model_cfg_for_attn["hidden_size"] // _H_q_for_attn)
        _fa3_meta = (build_fa3_decode_meta_buf(B, _H_kv_for_attn, cfg.device,
                                               max_seqlen_k=cfg.max_seq_len,
                                               num_heads_q=_H_q_for_attn,
                                               headdim=_D_for_attn,
                                               block_size=cfg.block_size)
                     if _use_fa3_decode else None)
        if _fa3_meta is not None:
            self._fa3_decode_meta = _fa3_meta
        else:
            cg_result = build_flashinfer_cg_wrapper(B, max_blocks, cfg.device)
            if cg_result is not None:
                self._fi_cg_wrapper, self._fi_s_indptr, self._fi_s_indices, self._fi_s_last_pg = cg_result

        # Build graph size sweep: multiples of 4 up to B (e.g. [4,8,...,88]).
        # iter105: step=4 (was 8) — finer-grained graph selection reduces average
        # dummy-slot padding from 3.5 to 1.5 in CB mode.  22 sizes vs 11; each
        # graph takes ~10 MB extra (B×hidden tensors), well within H100 80 GB budget.
        _graph_sizes = sorted(set(range(4, B + 1, 4)) | {B})

        # Pre-allocate FA3 metadata buffers for every captured size.
        # Each size needs its own (cu_seqlens_q, q/k/v_descale, sched_meta_buf).
        _fa3_meta_dict: dict = {}
        if _use_fa3_decode:
            _fa3_meta_dict[B] = _fa3_meta   # reuse already-built B-max tuple
            for _sz in _graph_sizes:
                if _sz != B:
                    _fa3_meta_dict[_sz] = build_fa3_decode_meta_buf(
                        _sz, _H_kv_for_attn, cfg.device,
                        max_seqlen_k=cfg.max_seq_len,
                        num_heads_q=_H_q_for_attn,
                        headdim=_D_for_attn,
                        block_size=cfg.block_size,
                    )

        kv_label = "fp8" if self._kv_dtype == torch.float8_e4m3fn else cfg.kv_dtype
        _is_fp8_weights = getattr(self.model.layers[0], 'is_fp8', False)
        weights_label = "fp8" if _is_fp8_weights else str(dtype).replace("torch.", "")
        _attn_backend = ("FA3-decode+eager" if self._fa3_decode_meta is not None
                         else f"FlashInfer={'CG+eager' if self._fi_cg_wrapper else 'eager' if self.model._fi_wrapper else 'off'}")
        fi_label = f"{_attn_backend}  kv={kv_label}  weights={weights_label}"

        self._capture_cuda_graphs(_graph_sizes, _fa3_meta_dict)

        # Initialise CB slot tracking after graph capture.
        # No static tensor fills needed — _run_decode_cb packs values fresh each step.
        if cfg.continuous_batching:
            B = cfg.cuda_graph_batch_size
            self._cb_slot_seq = [-1] * B

        self._loaded = True

        n_blk = self.kv_cache.total_blocks
        print(
            f"[PagedRuntime] loaded {cfg.model_id}  "
            f"blocks={n_blk}  KV_capacity={n_blk * cfg.block_size:,} tokens  "
            f"CUDA_graph_B={cfg.cuda_graph_batch_size}  max_conc={cfg.max_concurrent_seqs}  {fi_label}"
        )

    def _allocate_kv_cache(self, model_config: dict, dtype: torch.dtype,
                           kv_dtype: "torch.dtype | None" = None) -> PagedKVCache:
        cfg = self.config
        num_layers = model_config["num_hidden_layers"]
        num_kv_heads = model_config.get(
            "num_key_value_heads", model_config["num_attention_heads"]
        )
        head_dim = model_config.get(
            "head_dim",
            model_config["hidden_size"] // model_config["num_attention_heads"],
        )
        # Use kv_dtype for block sizing if specified (fp8 = 1 byte, others = 2)
        cache_dtype = kv_dtype if kv_dtype is not None else dtype
        kv_dtype_bytes = 1 if cache_dtype == torch.float8_e4m3fn else 2

        device = cfg.device
        total_mem = torch.cuda.get_device_properties(device).total_memory
        used_mem = torch.cuda.memory_allocated(device)
        available = total_mem * cfg.gpu_memory_utilization - used_mem
        bytes_per_block = (
            2 * num_layers * num_kv_heads * cfg.block_size * head_dim * kv_dtype_bytes
        )
        total_blocks = max(1, int(available / bytes_per_block))

        kv = PagedKVCache(
            num_layers=num_layers,
            total_blocks=total_blocks,
            num_kv_heads=num_kv_heads,
            block_size=cfg.block_size,
            head_dim=head_dim,
            dtype=cache_dtype,   # KV cache stored in kv_dtype (fp8 or fp16)
            device=device,
        )

        # Reserve one dummy block for padded CUDA-graph slots.
        # The dummy block is always written/read by padded positions but its
        # data is never used for real outputs.
        self._dummy_block_id = kv._allocator._free.pop(0)  # reserve block 0

        return kv

    @torch.inference_mode()
    def _capture_cuda_graphs(self, sizes: list, fa3_meta_dict: dict) -> None:
        """Capture CUDA graphs for a sweep of batch sizes.

        For each B' in sizes, captures a separate CUDAGraph using B'-sized static
        tensors.  CB mode (_run_decode_cb) picks the smallest graph >= active
        sequence count, minimising dummy-slot padding overhead.

        The B_max graph (largest size) is aliased to self._graph / self._graph_static_*
        for backwards compatibility with the non-CB wave-batching path.
        """
        cfg       = self.config
        B_max     = cfg.cuda_graph_batch_size
        device    = cfg.device
        max_seq_len = cfg.max_seq_len
        block_size  = cfg.block_size
        max_blocks  = (max_seq_len + block_size - 1) // block_size

        self._graph_max_blocks    = max_blocks
        self._graph_sizes         = sorted(sizes)
        self._fa3_decode_meta_dict = fa3_meta_dict

        # Single FP8 kernel warmup covering all decode batch sizes.
        # warmup_ms already includes {1,16,32,64,128,B_max}; intermediate sizes
        # (8,24,40,...) compile on first pre-capture warmup iteration below.
        if getattr(self.model.layers[0], 'is_fp8', False):
            prefill_m    = min(cfg.max_prefill_tokens,
                               cfg.max_concurrent_seqs * cfg.chunk_size)
            mlp_warmup_m = (prefill_m + 1) // 2 if prefill_m > 20000 else prefill_m
            _warmup_fp8_kernels(self.model, batch_size=B_max, device=device,
                                prefill_m=mlp_warmup_m)
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()

        # Capture a graph for each size in the sweep.
        ms_K = cfg.multistep_decode_steps
        self._ms_K = ms_K

        for B in self._graph_sizes:
            fa3_meta = fa3_meta_dict.get(B)

            # ── static tensors for this size ──────────────────────────────────
            s_tids    = torch.zeros(B, dtype=torch.int64, device=device)
            s_pos     = torch.zeros(B, dtype=torch.int64, device=device)
            # Capture with large ctx so FA3 computes full SM grid
            _fa3_ctx  = max_seq_len if fa3_meta is not None else 1
            s_ctx     = torch.full((B,), _fa3_ctx, dtype=torch.int32, device=device)
            s_bt      = torch.full((B, max_blocks), self._dummy_block_id,
                                   dtype=torch.int32, device=device)
            s_tok2seq = torch.arange(B, dtype=torch.int32, device=device)

            # ── attention backend setup ────────────────────────────────────────
            if fa3_meta is not None:
                # iter128: sched_meta_buf is pre-computed at build time (invariant to
                # seqused_k), so no update_fa3_decode_meta() call needed here.
                torch.cuda.synchronize(device)
                self.model._fa3_decode_meta = fa3_meta

            elif self._fi_cg_wrapper is not None and B == B_max:
                # FlashInfer CG fallback — only valid for the full B_max graph.
                model_cfg = load_model_config(cfg.model_id)
                H_q  = model_cfg["num_attention_heads"]
                H_kv = model_cfg.get("num_key_value_heads", H_q)
                D    = model_cfg.get("head_dim", model_cfg["hidden_size"] // H_q)
                _w_dtype = self.model.layers[0].qkv_weight.dtype
                dtype = torch.bfloat16 if _w_dtype == torch.float8_e4m3fn else _w_dtype
                dummy_indptr  = torch.arange(B + 1, dtype=torch.int32, device=device)
                dummy_indices = torch.zeros(B, dtype=torch.int32, device=device)
                dummy_last_pg = torch.ones(B, dtype=torch.int32, device=device)
                self._fi_s_indptr[:B+1].copy_(dummy_indptr)
                self._fi_s_indices[:B].copy_(dummy_indices)
                self._fi_s_last_pg[:B].copy_(dummy_last_pg)
                import math
                self._fi_cg_wrapper.plan(
                    self._fi_s_indptr[:B+1], self._fi_s_indices[:B], self._fi_s_last_pg,
                    num_qo_heads=H_q, num_kv_heads=H_kv, head_dim=D,
                    page_size=block_size, sm_scale=1.0/math.sqrt(D),
                    q_data_type=dtype, kv_data_type=self._kv_dtype,
                )
                self.model._fi_cg_wrapper = self._fi_cg_wrapper

            # ── pre-capture warmup (3×) ────────────────────────────────────────
            for _ in range(3):
                self.model.forward_decode_only(
                    s_tids, s_pos, s_ctx, s_bt, s_tok2seq, self.kv_cache
                )
            torch.cuda.synchronize(device)

            # ── capture ───────────────────────────────────────────────────────
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                s_out = self.model.forward_decode_only(
                    s_tids, s_pos, s_ctx, s_bt, s_tok2seq, self.kv_cache
                )
                s_tids.copy_(s_out.argmax(dim=-1))
            torch.cuda.synchronize(device)

            self._graphs[B] = (g, s_tids, s_pos, s_ctx, s_bt, s_tok2seq, s_out)

        # ── alias B_max graph to self._graph / self._graph_static_* ─────────
        # Non-CB paths (_run_decode_graph, _run_multistep_decode_graph) use these.
        g, s_tids, s_pos, s_ctx, s_bt, s_tok2seq, s_out = self._graphs[B_max]
        self._graph              = g
        self._graph_static_tids  = s_tids
        self._graph_static_pos   = s_pos
        self._graph_static_ctx   = s_ctx
        self._graph_static_bt    = s_bt
        self._graph_static_tok2seq = s_tok2seq
        self._graph_static_out   = s_out

        # Restore model's FA3 meta to B_max version for non-CB path.
        if fa3_meta_dict.get(B_max) is not None:
            self.model._fa3_decode_meta = fa3_meta_dict[B_max]
            self._fa3_decode_meta       = fa3_meta_dict[B_max]

        # Multi-step history buffer (non-CB wave-batching only, always B_max).
        self._ms_tids_history = torch.zeros(ms_K, B_max, dtype=torch.int64, device=device)

        # CB multi-step history buffers (one per graph size).
        self._cb_ms_history = {}
        for B in self._graph_sizes:
            self._cb_ms_history[B] = torch.zeros(ms_K, B, dtype=torch.int64, device=device)

    # ── speculative decode helpers ──────────────────────────────────────────

    def _update_bigram(self, prev_tok: int, next_tok: int) -> None:
        """Record a token transition for the bigram draft table."""
        if prev_tok not in self._bigram_counts:
            self._bigram_counts[prev_tok] = {}
        counts = self._bigram_counts[prev_tok]
        counts[next_tok] = counts.get(next_tok, 0) + 1
        # Update argmax incrementally
        cur_best = self._bigram_best.get(prev_tok)
        if cur_best is None or counts[next_tok] > counts.get(cur_best, 0):
            self._bigram_best[prev_tok] = next_tok
        self._bigram_observations += 1

    def _update_bigram_batch(self, tokens: list) -> None:
        """Record consecutive token transitions from a list."""
        for i in range(len(tokens) - 1):
            self._update_bigram(tokens[i], tokens[i + 1])

    def _run_decode_speculative(self, decode_seqs: list) -> tuple:
        """Speculative decode: draft variable K tokens per seq, verify in one eager pass.

        Per-sequence K_i = min(K, remaining_i - 1) ensures we never write KV
        entries beyond the pre-allocated block range, while allowing spec decode
        to stay active even when some sequences are near completion.

        Returns (new_tokens_per_seq, n_accepted_per_seq) where:
        - new_tokens_per_seq[i] is a list of accepted tokens for sequence i
        - n_accepted_per_seq[i] is the number of tokens to advance (1..K_i+1)
        """
        K = self._spec_K
        N = len(decode_seqs)
        kv = self.kv_cache
        device = self.config.device
        _bigram = self._bigram_best
        _bs = kv.block_size

        # Compute per-sequence K_i: min(K, remaining-1, allocated_block_headroom)
        k_per_seq = [0] * N
        _all_same_k = True
        for i, seq in enumerate(decode_seqs):
            remaining = seq.max_new_tokens - len(seq.generated_ids)
            ctx = kv.get_seq_len(seq.seq_id)
            max_pos = len(kv._block_tables[seq.seq_id]) * _bs - 1
            k_i = min(K, remaining - 1, max_pos - ctx)
            k_per_seq[i] = max(0, k_i)
            if k_per_seq[i] != K:
                _all_same_k = False

        # Build flat tensors with variable-length entries per sequence.
        # When all K_i == K, use the pre-allocated constant-stride buffers
        # for zero-overhead hot path.  Otherwise, build variable-length tensors.
        if _all_same_k:
            _KP1 = K + 1
            _T = N * _KP1
            # Lazily allocate static CPU buffers for the common case.
            if not hasattr(self, '_spec_flat_tids_cpu') or self._spec_flat_tids_cpu.shape[0] < _T:
                self._spec_flat_tids_cpu = torch.zeros(_T, dtype=torch.int64)
                self._spec_flat_pos_cpu = torch.zeros(_T, dtype=torch.int64)
                self._spec_tok2seq_cpu = torch.zeros(_T, dtype=torch.int32)
                for _i in range(N):
                    self._spec_tok2seq_cpu[_i * _KP1 : (_i + 1) * _KP1] = _i
                self._spec_cu_cpu = torch.arange(N + 1, dtype=torch.int32) * _KP1

            flat_tids = self._spec_flat_tids_cpu
            flat_pos = self._spec_flat_pos_cpu

            drafts = [None] * N
            seq_ids = [0] * N
            prefill_context_lens = [0] * N
            _qlens = [_KP1] * N

            for i, seq in enumerate(decode_seqs):
                ctx = kv.get_seq_len(seq.seq_id)
                seq_ids[i] = seq.seq_id
                prefill_context_lens[i] = ctx
                base = i * _KP1
                tok = seq.last_token
                flat_tids[base] = tok
                d = [0] * K
                for j in range(K):
                    tok = _bigram.get(tok, 0)
                    d[j] = tok
                    flat_tids[base + 1 + j] = tok
                drafts[i] = d
                for j in range(_KP1):
                    flat_pos[base + j] = ctx + j

            token_ids_t = flat_tids[:_T].to(device, non_blocking=True)
            positions_t = flat_pos[:_T].to(device, non_blocking=True)
            tok2seq_t = self._spec_tok2seq_cpu[:_T].to(device, non_blocking=True)
            cu_t = self._spec_cu_cpu[:N + 1].to(device, non_blocking=True)
        else:
            # Variable K path: build tensors with per-sequence lengths.
            _qlens = [k_per_seq[i] + 1 for i in range(N)]
            _T = sum(_qlens)
            flat_tids_list = []
            flat_pos_list = []
            tok2seq_list = []
            cu = [0]

            drafts = [None] * N
            seq_ids = [0] * N
            prefill_context_lens = [0] * N

            for i, seq in enumerate(decode_seqs):
                ki = k_per_seq[i]
                ctx = kv.get_seq_len(seq.seq_id)
                seq_ids[i] = seq.seq_id
                prefill_context_lens[i] = ctx
                tok = seq.last_token
                flat_tids_list.append(tok)
                d = []
                for j in range(ki):
                    tok = _bigram.get(tok, 0)
                    d.append(tok)
                    flat_tids_list.append(tok)
                drafts[i] = d
                for j in range(ki + 1):
                    flat_pos_list.append(ctx + j)
                tok2seq_list.extend([i] * (ki + 1))
                cu.append(cu[-1] + ki + 1)

            token_ids_t = torch.tensor(flat_tids_list, dtype=torch.int64, device=device)
            positions_t = torch.tensor(flat_pos_list, dtype=torch.int64, device=device)
            tok2seq_t = torch.tensor(tok2seq_list, dtype=torch.int32, device=device)
            cu_t = torch.tensor(cu, dtype=torch.int32, device=device)

        # Block tables for all N sequences (cached: only rebuild on composition change)
        _bt_ver = self.scheduler._decoding_version
        if not hasattr(self, '_spec_bt_cache') or self._spec_bt_ver != _bt_ver:
            max_blocks_needed = max(
                len(kv._block_tables[sid]) for sid in seq_ids
            )
            self._spec_bt_cache = kv.get_block_tables_tensor(seq_ids, max_blocks=max_blocks_needed)
            self._spec_bt_ver = _bt_ver
        block_tables = self._spec_bt_cache

        meta = SequenceMetadata(
            prefill_seq_ids=seq_ids,
            prefill_query_lens=_qlens,
            prefill_context_lens=prefill_context_lens,
            decode_seq_ids=[],
            decode_context_lens=[],
            block_tables=block_tables,
            token_to_seq=tok2seq_t,
            token_positions=positions_t.to(torch.int32),
            cu_prefill_seqlens=cu_t,
            prefill_is_last_chunk=[True] * N,
        )

        # Run verification forward pass — logits for ALL tokens
        logits = self.model.forward_paged(
            token_ids_t, positions_t, self.kv_cache, meta,
            return_all_logits=True,
        )  # [_T, vocab_size]

        # Accept/reject via argmax comparison (per-sequence variable K)
        all_logit_ids = logits.argmax(dim=-1).tolist()  # [_T]

        new_tokens_per_seq = [None] * N
        n_accepted_per_seq = [0] * N

        offset = 0
        for i in range(N):
            ki = k_per_seq[i]
            verified_tok = all_logit_ids[offset]  # model's next token (always accepted)
            accepted = [verified_tok]

            for j in range(ki):
                if all_logit_ids[offset + j] == drafts[i][j]:
                    accepted.append(all_logit_ids[offset + j + 1])
                else:
                    break

            new_tokens_per_seq[i] = accepted
            n_accepted_per_seq[i] = len(accepted)

            # Update bigram table with observed transitions
            prev = decode_seqs[i].last_token
            for tok in accepted:
                self._update_bigram(prev, tok)
                prev = tok

            offset += ki + 1

        return new_tokens_per_seq, n_accepted_per_seq

    # ── continuous-batching slot management ───────────────────────────────────

    def _cb_release_slot(self, seq_id: int) -> None:
        """No-op in packing mode.

        _run_decode_cb packs active sequences into fresh positions 0..N-1 each step,
        so there are no fixed slot assignments to release.  The method is retained
        so step() callers need no change.
        """

    def _run_decode_cb(self, decode_seqs: list) -> list:
        """CB single-step decode: pick smallest fitting graph, pack active seqs, replay.

        Sequences are packed into positions 0..N-1 of the chosen B'-sized graph.
        Remaining positions 0..B'-1 past N are padded with dummy values (ctx=1,
        block=_dummy_block_id) and their output tokens are discarded.

        Picking the smallest graph >= N minimises dummy-slot overhead vs always
        running the full B_max=88 graph (matches vLLM's multi-size graph strategy).
        """
        N      = len(decode_seqs)
        kv     = self.kv_cache
        device = self.config.device
        MB     = self._graph_max_blocks
        dummy  = self._dummy_block_id

        # Choose smallest captured graph that fits all N active sequences.
        B_prime = next(s for s in self._graph_sizes if s >= N)
        g, s_tids, s_pos, s_ctx, s_bt, _, _ = self._graphs[B_prime]

        # Determine if block tables need copying this step.
        # Block tables are constant unless:
        #   (a) the packed-position assignments changed (seq set or B_prime changed), OR
        #   (b) a sequence crossed a block boundary (ctx % block_size == 0 → new block).
        # Skipping unnecessary copies eliminates 88 torch.tensor()+copy_() calls/step.
        # iter66: use scheduler._decoding_version (O(1) int compare) instead of building
        # tuple(seq_ids) and comparing tuples (O(N)) — saves ~18µs per stable step.
        _curr_version = self.scheduler._decoding_version
        _skip_bt = (
            _curr_version == self._last_cb_version
            and B_prime == self._last_cb_b_prime
        )
        self._last_cb_version = _curr_version
        self._last_cb_b_prime = B_prime

        # Pack N active sequences into positions 0..N-1.
        # iter65: For stable batches (same seq composition, _skip_bt=True), s_tids[:N]
        # already holds correct tokens from the previous replay's in-graph argmax.
        # Replace N×3 scalar GPU kernel writes (264 per step at B=88) with:
        #   - stable case:  2 in-place GPU tensor adds (s_pos[:N]+1, s_ctx[:N]+1)
        #                   + local Python ctx cache (no GPU ops for tids)
        #   - change case:  3 batch GPU copies (torch.tensor + copy_()) vs 264 scalar writes
        # Eliminates ~262 GPU kernel serializations per stable step → ~1% speedup.
        if _skip_bt and self._cb_stable:
            # Stable composition: advance positions/contexts directly on GPU.
            # iter68: ctxs list comprehension eliminated entirely — on stable steps
            # the Python list was computed only to be stored back into self._cb_ctxs,
            # which was then incremented again next step (circular, zero other uses).
            # The GPU tensors s_pos/s_ctx are already correct; add_(1) is all we need.
            s_pos[:N].add_(1)
            s_ctx[:N].add_(1)
        else:
            # Composition changed: build ctxs from kv and batch-copy to GPU tensors.
            # 3 batch GPU copies replace 264 scalar GPU kernel writes.
            ctxs = [kv.get_seq_len(seq.seq_id) for seq in decode_seqs]
            if N > 0:
                s_tids[:N].copy_(torch.tensor(
                    [seq.last_token for seq in decode_seqs], dtype=torch.int64, device=device))
                s_pos[:N].copy_(torch.tensor(ctxs, dtype=torch.int64, device=device))
                s_ctx[:N].copy_(torch.tensor(
                    [c + 1 for c in ctxs], dtype=torch.int32, device=device))
            self._cb_stable = True

        # Block table update.
        if not _skip_bt:
            # Composition changed: rebuild all N block tables in one GPU call.
            # Building a single [B_prime, MB] tensor from a Python list-of-lists
            # replaces N separate torch.tensor(bt_row, device='cuda') + H2D ops —
            # each carrying ~15µs per-call CUDA overhead. One call pays that overhead
            # once (~60µs total) regardless of N, saving ~N × 15µs per change step.
            dummy_row = [dummy] * MB
            bt_rows = []
            for seq in decode_seqs:
                bt = kv._block_tables[seq.seq_id]
                n  = min(len(bt), MB)
                row = list(bt[:n])
                if n < MB:
                    row += [dummy] * (MB - n)
                bt_rows.append(row)
            # Pad graph slots beyond N with dummy block IDs.
            for _ in range(B_prime - N):
                bt_rows.append(dummy_row)
            s_bt.copy_(torch.tensor(bt_rows, dtype=torch.int32, device=device))
        # else: _skip_bt=True — block tables are constant throughout CB decode.
        # All blocks are pre-allocated at admission time (allocate_seq allocates the full
        # ISL+OSL quota upfront); the initial composition-change copy above already wrote
        # every block ID to s_bt.  iter66: eliminate the per-boundary copy loop — it was
        # re-copying data that was already correct (no dynamic block allocation in CB mode).

        # Pad tids/pos/ctx for dummy graph slots (s_bt already padded above).
        if N < B_prime:
            s_tids[N:B_prime].fill_(0)
            s_pos[N:B_prime].fill_(0)
            s_ctx[N:B_prime].fill_(1)

        # iter128: FA3 sched_meta is pre-computed at build time (invariant to seqused_k).
        # Just set the model's fa3_decode_meta to the correct B_prime-sized tuple.
        if (fa3_meta := self._fa3_decode_meta_dict.get(B_prime)) is not None:
            self.model._fa3_decode_meta = fa3_meta

        g.replay()

        # s_tids[0..N-1] now hold the argmax tokens for the N active sequences.
        # For sequences needing non-greedy sampling, resample from logits (in s_out).
        _, s_out_buf = self._graphs[B_prime][-2:]  # (s_tok2seq, s_out)
        if any(_needs_sampling(seq) for seq in decode_seqs):
            for i, seq in enumerate(decode_seqs):
                if _needs_sampling(seq):
                    s_tids[i] = _sample_from_logits(
                        s_out_buf[i], seq.temperature, seq.top_k, seq.top_p)

        # .tolist() does one GPU→CPU batch transfer instead of N individual .item() calls,
        # saving N-1 round-trips (each ~2µs Python + CUDA overhead) per decode step.
        return s_tids[:N].tolist()

    def _run_decode_cb_multistep(self, decode_seqs: list, K: int) -> list[list[int]]:
        """CB multi-step decode: K graph replays with one GPU-CPU sync.

        Identical setup to _run_decode_cb for the first step, then K-1 additional
        replays with only s_pos/s_ctx advancement and FA3 metadata updates between
        them.  Eliminates K-1 CPU-GPU sync gaps per K-step batch.

        iter96: FA3 metadata updated once per batch (not per step) since
        block_size=10240 means no block boundary is ever crossed during decode.
        K is now dynamic: min(K_max, _min_remaining-1), so multistep fires
        whenever ≥2 safe steps remain.

        Requires: scheduler._min_remaining > 1 (at least 2 safe steps).
        """
        N      = len(decode_seqs)
        kv     = self.kv_cache
        device = self.config.device
        MB     = self._graph_max_blocks
        dummy  = self._dummy_block_id
        block_size = self.config.block_size

        # Choose smallest captured graph that fits all N active sequences.
        B_prime = next(s for s in self._graph_sizes if s >= N)
        g, s_tids, s_pos, s_ctx, s_bt, _, _ = self._graphs[B_prime]

        # Version tracking (same as _run_decode_cb).
        _curr_version = self.scheduler._decoding_version
        _skip_bt = (
            _curr_version == self._last_cb_version
            and B_prime == self._last_cb_b_prime
        )
        self._last_cb_version = _curr_version
        self._last_cb_b_prime = B_prime

        # First step setup (same as _run_decode_cb).
        if _skip_bt and self._cb_stable:
            s_pos[:N].add_(1)
            s_ctx[:N].add_(1)
        else:
            ctxs = [kv.get_seq_len(seq.seq_id) for seq in decode_seqs]
            if N > 0:
                s_tids[:N].copy_(torch.tensor(
                    [seq.last_token for seq in decode_seqs], dtype=torch.int64, device=device))
                s_pos[:N].copy_(torch.tensor(ctxs, dtype=torch.int64, device=device))
                s_ctx[:N].copy_(torch.tensor(
                    [c + 1 for c in ctxs], dtype=torch.int32, device=device))
            self._cb_stable = True

        # Block table (same as _run_decode_cb).
        if not _skip_bt:
            dummy_row = [dummy] * MB
            bt_rows = []
            for seq in decode_seqs:
                bt = kv._block_tables[seq.seq_id]
                n  = min(len(bt), MB)
                row = list(bt[:n])
                if n < MB:
                    row += [dummy] * (MB - n)
                bt_rows.append(row)
            for _ in range(B_prime - N):
                bt_rows.append(dummy_row)
            s_bt.copy_(torch.tensor(bt_rows, dtype=torch.int32, device=device))

        # Pad dummy slots.
        if N < B_prime:
            s_tids[N:B_prime].fill_(0)
            s_pos[N:B_prime].fill_(0)
            s_ctx[N:B_prime].fill_(1)

        hist = self._cb_ms_history[B_prime]  # [K_max, B_prime]

        # iter96: hoist FA3 metadata update + dict lookup outside the K-step loop.
        # With block_size=10240 (= max_model_len), no sequence ever crosses a KV block
        # boundary during decode (max ctx 9216 < 10240).  The FA3 scheduler metadata
        # encodes SM work scheduling, not the actual attention window (that's seqused_k).
        # A ±K token error in the scheduling metadata is negligible (<0.2% of ctx).
        # This matches the non-CB multistep which already updates once per batch.
        # iter128: FA3 sched_meta is pre-computed at build time (invariant to seqused_k).
        _fa3_meta = self._fa3_decode_meta_dict.get(B_prime)
        if _fa3_meta is not None:
            self.model._fa3_decode_meta = _fa3_meta

        # K graph replays: GPU-only between steps (no CPU-GPU sync).
        for k in range(K):
            g.replay()
            hist[k, :B_prime].copy_(s_tids)  # async GPU→GPU

            if k < K - 1:
                s_pos[:N].add_(1)
                s_ctx[:N].add_(1)

        # Single GPU-CPU sync: blocks until all K replays and copies complete.
        return hist[:K, :N].tolist()  # [[N], [N], ..., [N]] × K

    def _run_decode_graph(
        self,
        token_ids: torch.Tensor,          # [B] int64
        write_positions: torch.Tensor,    # [B] int64
        block_tables: torch.Tensor,       # [B, actual_max_blocks] int32
        decode_context_lens_cpu: list,    # [B] Python ints — ctx BEFORE write
    ) -> torch.Tensor:                    # [B] int64 — argmax token IDs
        """Update static tensors (+ re-plan FlashInfer) then replay the graph."""
        B  = token_ids.shape[0]
        MB = block_tables.shape[1]

        # ── Reuse persistent decode tensors (pre-allocated, updated in-place) ──
        # On the first decode step, initialise from the scheduler-supplied tensors.
        # On subsequent steps, avoid torch.tensor() allocations: just add 1 in-place.
        if self._static_ctx_before is None:
            self._static_ctx_before = write_positions.to(torch.int32).clone()
            self._static_positions  = write_positions.clone()
            self._static_token_ids  = token_ids.clone()
        else:
            self._static_ctx_before.add_(1)
            self._static_positions.add_(1)
            self._static_token_ids.copy_(token_ids)   # always fresh from argmax

        self._graph_static_tids.copy_(self._static_token_ids)
        self._graph_static_pos.copy_(self._static_positions)
        ctx_after_t = self._static_ctx_before + 1
        self._graph_static_ctx.copy_(ctx_after_t)

        # Block tables: only copy on first decode step; constant thereafter.
        if not self._csr_cache_valid:
            self._graph_static_bt[:, :MB].copy_(block_tables)
            if MB < self._graph_max_blocks:
                self._graph_static_bt[:, MB:].fill_(self._dummy_block_id)

        if self._fa3_decode_meta is not None:
            # iter128: FA3 sched_meta is pre-computed at build time (invariant to seqused_k).
            # No update needed — just mark block tables as cached.
            self._csr_cache_valid = True
        elif self._fi_cg_wrapper is not None:
            # ── FlashInfer CSR: cache indptr+indices, update only last_pg per step ──
            import math
            block_size = self.config.block_size
            # last_pg = ctx_after % block_size (or block_size if 0)
            last_pg_cpu = [
                ((c + 1) % block_size) or block_size
                for c in decode_context_lens_cpu
            ]
            n_idx = sum(
                (c + 1 + block_size - 1) // block_size
                for c in decode_context_lens_cpu
            )

            # Block boundary: a new KV block was just entered for at least one seq
            # (last_pg==1 means ctx_after is the first slot of a new block).
            is_boundary = (not self._csr_cache_valid) or any(
                lp == 1 for lp in last_pg_cpu
            )

            if is_boundary:
                # Full rebuild: block structure changed
                indptr, indices, _ = _block_tables_to_csr(
                    block_tables, ctx_after_t, block_size
                )
                self._fi_s_indptr[:B+1].copy_(indptr)
                self._fi_s_indices[:n_idx].copy_(indices)
                self._csr_cached_n_idx = n_idx
                self._csr_cache_valid  = True
            else:
                n_idx = self._csr_cached_n_idx

            # last_pg changes every step.
            # Non-boundary: all values increment by 1 — single in-place GPU add,
            # no Python tensor allocation.
            # Boundary: either uniform fill(1) (all seqs hit boundary together)
            # or per-entry copy (rare, non-uniform case).
            if is_boundary:
                if len(set(last_pg_cpu)) == 1:
                    self._fi_s_last_pg[:B].fill_(last_pg_cpu[0])
                else:
                    self._fi_s_last_pg[:B].copy_(
                        torch.tensor(last_pg_cpu, dtype=torch.int32,
                                     device=self.config.device)
                    )
            else:
                self._fi_s_last_pg[:B].add_(1)

            m = self.model
            H_q  = m.num_attention_heads
            H_kv = m.num_kv_heads
            D    = m.head_dim
            # Use compute dtype (bf16), not weight dtype (may be fp8)
            _w_dtype = m.layers[0].qkv_weight.dtype
            dtype = torch.bfloat16 if _w_dtype == torch.float8_e4m3fn else _w_dtype
            self._fi_cg_wrapper.plan(
                self._fi_s_indptr[:B+1],
                self._fi_s_indices[:n_idx],
                self._fi_s_last_pg,
                num_qo_heads=H_q, num_kv_heads=H_kv,
                head_dim=D, page_size=self.config.block_size,
                sm_scale=1.0/math.sqrt(D),
                q_data_type=dtype, kv_data_type=self._kv_dtype,
            )

        self._graph.replay()
        # _graph_static_tids now holds argmax(logits) — updated inside the graph.
        return self._graph_static_tids  # [B] int64

    def _run_multistep_decode_graph(
        self,
        token_ids: torch.Tensor,         # [B] int64 — initial tokens from schedule()
        write_positions: torch.Tensor,   # [B] int64 — write positions from schedule()
        block_tables: torch.Tensor,      # [B, actual_max_blocks] int32
    ) -> list[list[int]]:               # K lists of B token IDs (one list per step)
        """Replay the CUDA graph K times per CPU interaction.

        Eliminates K-1 of every K ~0.5ms CPU-overhead intervals by letting the
        graph self-feed token IDs via the in-graph argmax.  Steps 0..K-1 run
        entirely on the GPU; a single GPU-CPU sync (.tolist()) returns all tokens.

        FA3 scheduler metadata is updated once per K-step batch.  This is valid
        because block_size=10240 = max_model_len — no block boundary is ever
        crossed during decode (max ctx 9216 < 10240).
        """
        K  = self._ms_K
        MB = block_tables.shape[1]

        # Always initialise from fresh schedule() data (correct after on_step_complete).
        self._graph_static_tids.copy_(token_ids)
        self._graph_static_pos.copy_(write_positions)
        ctx_after = write_positions.to(torch.int32) + 1
        self._graph_static_ctx.copy_(ctx_after)

        # Block tables: only copy at the start of each decode wave (constant during decode).
        if not self._csr_cache_valid:
            self._graph_static_bt[:, :MB].copy_(block_tables)
            if MB < self._graph_max_blocks:
                self._graph_static_bt[:, MB:].fill_(self._dummy_block_id)
            self._csr_cache_valid = True

        # iter128: FA3 sched_meta is pre-computed at build time (invariant to seqused_k).
        # No update needed before graph replays.

        # K graph replays: GPU-only, no CPU-GPU sync between steps.
        # After each replay, _graph_static_tids holds the argmax for that step.
        # GPU→GPU async copy captures the tokens; ctx/pos advance prepares step k+1.
        for k in range(K):
            self._graph.replay()
            self._ms_tids_history[k].copy_(self._graph_static_tids)  # async GPU→GPU
            if k < K - 1:
                self._graph_static_ctx.add_(1)  # GPU async: advance seqused_k
                self._graph_static_pos.add_(1)  # GPU async: advance rope position

        # Single GPU-CPU sync: blocks until all K replays and copies complete.
        tokens = self._ms_tids_history.tolist()  # [[B], [B], ..., [B]] × K

        # Invalidate persistent single-step tensors so _run_decode_graph (if called
        # as fallback for the next batch) reinitialises from schedule() data.
        self._static_ctx_before = None
        self._static_positions  = None
        self._static_token_ids  = None

        return tokens

    # ── public API ─────────────────────────────────────────────────────────────

    def submit(
        self,
        prompt: str,
        max_new_tokens: int = 128,
        eos_token_id: Optional[int] = None,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
    ) -> int:
        """Tokenise and enqueue a prompt. Returns seq_id.

        Args:
            ignore_eos: If True, never stop on EOS — always generate max_new_tokens.
                        Matches vLLM's --ignore-eos flag for fair throughput comparison.
        """
        assert self._loaded, "Call load() first"
        if not ignore_eos and eos_token_id is None and self.tokenizer is not None:
            eos_token_id = self.tokenizer.eos_token_id
        prompt_ids = self.tokenizer.encode(prompt)
        return self.scheduler.add_request(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    @torch.inference_mode()
    def step(self) -> list[tuple[int, str]]:
        """Run one iteration. Returns (seq_id, text) for completed sequences."""
        assert self._loaded
        if not self.scheduler.has_work():
            return []

        _cb_active = (
            self.config.continuous_batching
            and self._cb_slot_seq is not None
        )

        # iter66 CB fast path: when no seqs are waiting or prefilling, skip schedule()
        # entirely and get decode_seqs directly from the scheduler's _decoding dict.
        # schedule() builds token_ids_t, positions_t, SequenceMetadata (unused in CB
        # path) — skipping saves ~74µs of Python + GPU overhead per stable decode step.
        # iter67: cache the decode_seqs list — reuse it when _decoding_version is
        # unchanged (no completions/admissions since last step), saving ~2-3µs/step.
        if _cb_active and not self.scheduler._waiting and not self.scheduler._prefilling:
            _ver = self.scheduler._decoding_version
            if _ver != self._cached_decode_version:
                self._cached_decode_seqs    = list(self.scheduler._decoding.values())
                self._cached_decode_version = _ver
            decode_seqs  = self._cached_decode_seqs
            prefill_seqs = []
            is_last_chunk = []
            B_decode = len(decode_seqs)
            use_graph = self._graph is not None and B_decode > 0
        else:
            meta, token_ids, positions, prefill_seqs, is_last_chunk, decode_seqs = (
                self.scheduler.schedule()
            )
            B_decode = len(decode_seqs)
            use_graph = (
                self._graph is not None
                and len(prefill_seqs) == 0       # decode-only step
                and B_decode > 0
                and (
                    B_decode == self.config.cuda_graph_batch_size   # original: exact batch
                    or _cb_active                                    # CB: any non-empty batch
                )
            )

        # When prefill is active, a new decode wave is starting.
        # Reset all cached decode state so it's re-initialised on the next decode step.
        # NOTE: decouple from _csr_cache_valid — FA3 path never sets _csr_cache_valid=True,
        # so without this unconditional reset, _static_ctx_before/positions would carry
        # over from the previous wave and inflate seqused_k by ~1023 tokens in waves 2-5.
        if len(prefill_seqs) > 0:
            self._csr_cache_valid   = False
            self._static_ctx_before = None
            self._static_positions  = None
            self._static_token_ids  = None
            # First step of a new prefill wave (no decode seqs yet): flush the PyTorch
            # allocator cache.  After many decode steps the cache contains many small
            # fragmented blocks.  The first chunked-prefill step for all 88 seqs needs
            # a 2.06 GiB contiguous block for gate_up output [45056, 24576] bf16.
            # empty_cache() returns fragmented blocks to CUDA (making them truly free
            # and coalesceable by cudaMalloc), so the large gate_up alloc succeeds.
            # Cost: ~1 ms per call × 7 waves = negligible vs. 240 s benchmark.
            if B_decode == 0:
                torch.cuda.empty_cache()

        # Check if any decode sequence requires non-greedy sampling.
        # When true, disable multistep paths (which rely on in-graph argmax feedback)
        # and apply sampling after graph replay in single-step paths.
        _any_sampling = decode_seqs and any(_needs_sampling(seq) for seq in decode_seqs)

        if use_graph:
            if _cb_active:
                # Speculative decode path: when bigram table is ready, draft tokens
                # per sequence and verify in one eager forward pass.
                # Variable K per sequence: K_i = min(K, remaining_i - 1) avoids
                # writing beyond allocated KV blocks while keeping spec decode
                # active even when some sequences are near completion.
                _use_spec = (
                    self.config.spec_decode
                    and self._bigram_ready
                    and len(decode_seqs) > 0
                )
                if _use_spec:
                    tokens_per_seq, n_accepted = self._run_decode_speculative(decode_seqs)
                    # Diagnostic counters
                    if not hasattr(self, '_spec_steps'):
                        self._spec_steps = 0
                        self._spec_tokens = 0
                    self._spec_steps += 1
                    self._spec_tokens += sum(n_accepted)
                    completed_raw = self.scheduler.on_speculative_step_complete(
                        decode_seqs, tokens_per_seq, n_accepted,
                    )
                    # Reset CB cached state after speculative step (seq_lens changed
                    # by variable amounts, invalidating all cached GPU tensors).
                    self._cb_stable = False
                    self._last_cb_version = -1
                    self._csr_cache_valid = False
                else:
                    # CB multistep: batch K graph replays.  Eliminates K-1
                    # CPU-GPU sync gaps per batch.
                    # iter116: K = min(K_max, _min_rem) includes the completion
                    # step itself, eliminating the single-step tail entirely.
                    # on_step_complete's slow path fires on the last call
                    # (when _min_remaining reaches 0) and handles completion
                    # correctly — no extra graph replay after the batch.
                    _ms_K = self._ms_K
                    _min_rem = self.scheduler._min_remaining
                    if _ms_K > 1 and _min_rem > 1 and not _any_sampling:
                        _actual_K = min(_ms_K, _min_rem)
                        all_K_tokens = self._run_decode_cb_multistep(
                            decode_seqs, _actual_K)
                        completed_raw = []
                        for _k_tokens in all_K_tokens:
                            completed_raw.extend(
                                self.scheduler.on_step_complete(
                                    [], [], decode_seqs, _k_tokens)
                            )
                    else:
                        # Normal CB single-step decode path.
                        new_tokens = self._run_decode_cb(decode_seqs)
                        # Collect bigram stats BEFORE on_step_complete
                        # (which mutates last_token).
                        if not self._bigram_ready:
                            for seq, tok in zip(decode_seqs, new_tokens):
                                self._update_bigram(seq.last_token, tok)
                            if self._bigram_observations >= 500:
                                self._bigram_ready = True
                        completed_raw = self.scheduler.on_step_complete(
                            prefill_seqs, is_last_chunk, decode_seqs,
                            new_tokens
                        )
                for seq_id, _ in completed_raw:
                    self._cb_release_slot(seq_id)
            else:
                # Original wave-batching paths (CB disabled).
                # Multi-step guard: only use K-step path when no sequence will complete
                # within K steps.  Avoids accessing freed KV blocks for finished seqs.
                if self._ms_K > 1 and decode_seqs:
                    _min_rem = min(
                        seq.max_new_tokens - len(seq.generated_ids)
                        for seq in decode_seqs
                    )
                else:
                    _min_rem = 0

                if self._ms_K > 1 and _min_rem >= self._ms_K and not _any_sampling:
                    # Multi-step path: K graph replays, one GPU-CPU sync for all K steps.
                    all_K_tokens = self._run_multistep_decode_graph(
                        token_ids, positions, meta.block_tables,
                    )
                    completed_raw = []
                    for _k_tokens in all_K_tokens:
                        completed_raw.extend(
                            self.scheduler.on_step_complete([], [], decode_seqs, _k_tokens)
                        )
                else:
                    # Single-step path: argmax computed inside graph; read _graph_static_tids.
                    tids_tensor = self._run_decode_graph(
                        token_ids,
                        positions,
                        meta.block_tables,
                        meta.decode_context_lens,
                    )
                    # Resample non-greedy sequences from logits (still in _graph_static_out).
                    if _any_sampling:
                        for i, seq in enumerate(decode_seqs):
                            if _needs_sampling(seq):
                                tids_tensor[i] = _sample_from_logits(
                                    self._graph_static_out[i],
                                    seq.temperature, seq.top_k, seq.top_p)
                    new_tokens = tids_tensor.tolist()
                    completed_raw = self.scheduler.on_step_complete(
                        prefill_seqs, is_last_chunk, decode_seqs, new_tokens
                    )
        else:
            logits = self.model.forward_paged(
                token_ids, positions, self.kv_cache, meta
            )
            if _any_sampling:
                # Mixed prefill+decode: sampling applies to decode positions only.
                # new_tokens order: last-chunk prefill tokens first, then decode tokens.
                n_pf = sum(1 for c in is_last_chunk if c)
                tok_list = logits[:n_pf].argmax(dim=-1).tolist() if n_pf > 0 else []
                for i, seq in enumerate(decode_seqs):
                    row = logits[n_pf + i]
                    if _needs_sampling(seq):
                        tok_list.append(_sample_from_logits(
                            row, seq.temperature, seq.top_k, seq.top_p))
                    else:
                        tok_list.append(row.argmax(dim=-1).item())
                new_tokens = tok_list
            else:
                new_tokens = logits.argmax(dim=-1).tolist()
            completed_raw = self.scheduler.on_step_complete(
                prefill_seqs, is_last_chunk, decode_seqs, new_tokens
            )
            # Release CB slots for sequences that completed during eager steps.
            # Without this, slots filled by sequences that finish during a mixed
            # prefill+decode step (forward_paged path) are never freed, causing
            # "all slots occupied" once enough completions accumulate.
            if _cb_active:
                for seq_id, _ in completed_raw:
                    self._cb_release_slot(seq_id)

        results = []
        for seq_id, gen_ids in completed_raw:
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append((seq_id, text))

        return results

    def submit_ids(
        self,
        token_ids: list[int],
        max_new_tokens: int = 128,
        eos_token_id: Optional[int] = None,
        ignore_eos: bool = False,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
    ) -> int:
        """Enqueue a request from raw token IDs, bypassing the tokenizer.

        Matches vLLM's --dataset-name random benchmark methodology: token IDs
        are submitted directly so the model processes exactly len(token_ids)
        input tokens, with no decode→string→re-encode inflation.
        """
        assert self._loaded, "Call load() first"
        if not ignore_eos and eos_token_id is None and self.tokenizer is not None:
            eos_token_id = self.tokenizer.eos_token_id
        # Seed bigram table from prompt tokens so spec decode warms up faster.
        if not self._bigram_ready and len(token_ids) > 1:
            tids = token_ids if isinstance(token_ids, list) else list(token_ids)
            # Sample up to 200 transitions from the prompt (avoid scanning long prompts)
            _step = max(1, (len(tids) - 1) // 200)
            for i in range(0, len(tids) - 1, _step):
                self._update_bigram(tids[i], tids[i + 1])
            if self._bigram_observations >= 500:
                self._bigram_ready = True
        return self.scheduler.add_request(
            prompt_ids=list(token_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    def generate(self, prompt: str, max_new_tokens: int = 128) -> str:
        """Convenience: submit one prompt, step until done, return generated text."""
        assert self._loaded
        seq_id = self.submit(prompt, max_new_tokens=max_new_tokens)
        while True:
            for rid, text in self.step():
                if rid == seq_id:
                    return text

    # ── diagnostics ────────────────────────────────────────────────────────────

    @property
    def num_free_blocks(self) -> int:
        return self.kv_cache.num_free_blocks if self.kv_cache else 0

    @property
    def num_used_blocks(self) -> int:
        return self.kv_cache.num_used_blocks if self.kv_cache else 0
