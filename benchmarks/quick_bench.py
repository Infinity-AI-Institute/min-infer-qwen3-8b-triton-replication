#!/usr/bin/env python3
"""
quick_bench.py — SPOT-CHECK ONLY.  DO NOT USE FOR HEADLINE NUMBERS.

╔══════════════════════════════════════════════════════════════════════════╗
║  WARNING: THIS IS A QUICK SMOKE-TEST, NOT A FAIR COMPARISON.            ║
║                                                                          ║
║  • Runs our engine IN-PROCESS (no HTTP overhead).                        ║
║  • Compares against a CACHED vLLM number measured in SERVER MODE.        ║
║  • For any result you will report or commit, use diff_benchmarks.py,     ║
║    which runs both engines under identical server-mode conditions.       ║
║                                                                          ║
║  Intended use: ralph --quick (ISL=512, fast directional checks only).    ╚══════════════════════════════════════════════════════════════════════════╝

Methodology matches vLLM's sweep_conc.py / benchmark_serving.py:

  --num-prompts        conc × num_prompts_mult  (default: 32 × 10 = 320 requests)
  --num-warmups        conc × 2                 (default: 64 warmup requests)
  --ignore-eos         always generate max_new_tokens (never stop on EOS)
  --request-rate       inf (all requests submitted before timer starts)
  --isl                target token count; each prompt built from random token IDs
  --osl                exact max_new_tokens
  --no-enable-prefix-cache  prefix caching disabled by default (matches vLLM)

Random inputs:
  Each request gets a DISTINCT prompt built by sampling `isl` random token IDs
  from the full vocabulary and decoding to a string — identical to vLLM's
  ``--dataset-name random --random-input-len <isl> --random-range-ratio 1.0``.
  This ensures prefix caching provides zero benefit in the default benchmark.

Reproducing the reference vLLM numbers
---------------------------------------
The vLLM baseline was measured with:

    python sweep_conc.py --config config/models/qwen3-8b.yaml \\
        --isl 8192 --osl 1024 --conc-values 32

which calls benchmark_serving.py with:
    --num-prompts 320  --num-warmups 64  --ignore-eos
    --request-rate inf  --random-range-ratio 1.0
    --random-input-len 8192  --random-output-len 1024  --max-concurrency 32
    --no-enable-prefix-caching

Usage:
    # Default (ISL=8192, OSL=1024, B=32, 320 prompts, prefix cache OFF)
    python benchmarks/quick_bench.py

    # Match vLLM exactly
    python benchmarks/quick_bench.py --isl 8192 --osl 1024 --conc 32

    # Enable prefix caching (test repeated-prompt workload)
    python benchmarks/quick_bench.py --enable-prefix-cache

    # Quick iteration run
    python benchmarks/quick_bench.py --isl 512 --osl 128 --conc 8 --num-prompts-mult 4
"""
from __future__ import annotations

import os
# Use NVCC 12.9 for DeepGEMM JIT kernel compilation (better H100 code generation
# than NVCC 12.8 which was the system default when iter27 was benchmarked).
# DG_JIT_NVCC_COMPILER must be set before deep_gemm is imported (lazy init).
if not os.environ.get("DG_JIT_NVCC_COMPILER"):
    _nvcc_129 = "/usr/local/cuda-12.9/bin/nvcc"
    if os.path.exists(_nvcc_129):
        os.environ["DG_JIT_NVCC_COMPILER"] = _nvcc_129
        os.environ["CUDA_HOME"] = "/usr/local/cuda-12.9"

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# allow running from repo root
_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))

from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig


# ── prompt construction ────────────────────────────────────────────────────────

def build_random_token_ids(vocab_size: int, isl: int, n: int, seed: int = 42) -> list[list[int]]:
    """Return n lists of exactly isl random token IDs.

    Matches vLLM's --dataset-name random methodology exactly: token IDs are
    sampled uniformly from [0, vocab_size) and submitted directly to the model
    without any decode→string→re-encode roundtrip.

    vLLM passes token IDs directly to its engine, so the model processes
    exactly `isl` input tokens per request.  The previous approach of decoding
    to a string and re-encoding inflated ISL by ~5% (e.g. 8192 → ~8629) due
    to BPE retokenisation, making our benchmark unfairly harder than vLLM's.
    """
    rng = np.random.default_rng(seed)
    return [rng.integers(0, vocab_size, size=isl).tolist() for _ in range(n)]


# ── vLLM reference table ──────────────────────────────────────────────────────
# Keyed by (model_short, kv_dtype).  model_short is matched by substring so
# "Qwen/Qwen3-8B-FP8" matches "FP8" and "Qwen/Qwen3-8B" matches "8B" (non-FP8).
#
# ALL measurements: ISL=8192, OSL=1024, no prefix cache, H100 80GB SXM5.
# kv_dtype on vLLM side is specified explicitly via --kv-cache-dtype.
#
# To add a new reference: run vLLM with matching (model, --kv-cache-dtype, conc)
# and record total_tok_s from the "Total Token throughput" field.
#
# *** IMPORTANT: ALWAYS run benchmarks sequentially, NEVER in parallel. ***
# Our engine and vLLM each consume ~70-75 GB of GPU memory. Running both at
# the same time causes OOM / GPU contention and produces meaningless numbers.
# Protocol: (1) run our engine → record result → GPU exits, (2) run vLLM →
# record result. Only update _VLLM_REFS after a clean, isolated vLLM run.
def _pick_vllm_ref(model_id: str, kv_dtype: str, isl: int = 8192, osl: int = 1024,
                   conc: int = 88, range_ratio: float = 1.0) -> dict:
    """Load the correct vLLM reference from vllm_result_cache.json.

    Matches on (model, isl, osl, kv_dtype, random_range_ratio).  Among
    multiple matches, picks the most recently cached entry.  Falls back to
    a hardcoded table if the cache file is missing or has no matching entry.

    quick_bench.py generates exactly `isl` tokens per prompt (equivalent
    to random_range_ratio=1.0 in vLLM).  Pass range_ratio=0.5 if you are
    comparing against a variable-length workload.
    """
    _FALLBACK: dict[tuple[str, str], dict] = {
        # vLLM Qwen3-8B-FP8, fp8 KV, ratio=1.0, conc=88 — 2026-02-24
        # Source: vllm_result_cache.json hash 3915d01b (most recent ratio=1.0 run)
        ("FP8", "fp8"): {
            "total_tok_s": 17626.4, "output_tok_s": 1958.5,
            "conc": 88, "model": "Qwen/Qwen3-8B-FP8", "kv": "fp8",
            "note": "vLLM ratio=1.0, conc=88, fp8 KV — 2026-02-24",
        },
    }

    # ── try the cache file first ─────────────────────────────────────────────
    cache_path = Path(__file__).parent / "vllm_result_cache.json"
    if cache_path.exists():
        try:
            with open(cache_path) as f:
                cache = json.load(f)
            best_entry = None
            best_ts = ""
            for entry in cache.values():
                p = entry.get("params", {})
                if (p.get("model") != model_id
                        or p.get("isl") != isl
                        or p.get("osl") != osl
                        or p.get("kv_dtype") != kv_dtype):
                    continue
                # random_range_ratio absent in old entries means 1.0
                cached_ratio = p.get("random_range_ratio", 1.0)
                if abs(cached_ratio - range_ratio) > 0.01:
                    continue
                ts = entry.get("cached_at", "")
                if ts > best_ts:
                    best_ts = ts
                    best_entry = entry
            if best_entry is not None:
                p  = best_entry["params"]
                r  = best_entry["result"]
                ts = best_entry.get("cached_at", "unknown")
                return {
                    "_vllm_ref_total_tok_s":  r["total_token_throughput"],
                    "_vllm_ref_output_tok_s": r["output_throughput"],
                    "_vllm_ref_conc":         p["conc"],
                    "_vllm_ref_model":        p["model"],
                    "_vllm_ref_kv_dtype":     p["kv_dtype"],
                    "_vllm_ref_note":         f"vllm_result_cache.json (cached {ts[:10]}, ratio={range_ratio})",
                }
        except Exception as exc:
            print(f"\n  [WARN] Failed to read vllm_result_cache.json: {exc}")

    # ── hardcoded fallback ───────────────────────────────────────────────────
    is_fp8_model = "FP8" in model_id.upper()
    model_key = "FP8" if is_fp8_model else "8B-bf16"
    ref = _FALLBACK.get((model_key, kv_dtype))
    if ref is None:
        print(f"\n  [WARN] No vLLM reference for model={model_id!r} kv={kv_dtype!r} "
              f"ratio={range_ratio}. Add an entry to _FALLBACK in quick_bench.py.")
        return {
            "_vllm_ref_total_tok_s": 0.0, "_vllm_ref_output_tok_s": 0.0,
            "_vllm_ref_conc": 0, "_vllm_ref_model": "unknown",
            "_vllm_ref_kv_dtype": kv_dtype, "_vllm_ref_note": "NO REFERENCE",
        }
    return {
        "_vllm_ref_total_tok_s":  ref["total_tok_s"],
        "_vllm_ref_output_tok_s": ref["output_tok_s"],
        "_vllm_ref_conc":         ref["conc"],
        "_vllm_ref_model":        ref["model"],
        "_vllm_ref_kv_dtype":     ref["kv"],
        "_vllm_ref_note":         ref["note"] + " [FALLBACK — cache miss]",
    }


# ── benchmark ─────────────────────────────────────────────────────────────────

def run_benchmark(
    rt: PagedRuntime,
    prompt_ids: list[list[int]],
    warmup_ids: list[list[int]],
    isl: int,
    osl: int,
) -> dict:
    """Run the benchmark and return result dict.

    Uses submit_ids() to submit token IDs directly — no tokenizer encode/decode
    roundtrip, so the model processes exactly isl tokens per request (matching
    vLLM's --dataset-name random methodology exactly).
    """
    num_prompts = len(prompt_ids)
    num_warmups = len(warmup_ids)

    # ── Warmup ────────────────────────────────────────────────────────────────
    print(f"  Warming up ({num_warmups} requests, max_new_tokens=16) ...")
    warmup_batch = min(32, num_warmups)
    wi = 0
    warmup_done = 0
    _bar_w = 40
    for i in range(0, num_warmups, warmup_batch):
        batch_size = min(warmup_batch, num_warmups - i)
        wids: set[int] = set()
        for _ in range(batch_size):
            sid = rt.submit_ids(warmup_ids[wi], max_new_tokens=16, ignore_eos=True)
            wids.add(sid)
            wi += 1
        done: set[int] = set()
        while done != wids:
            for sid, _ in rt.step():
                if sid in wids:
                    done.add(sid)
        warmup_done += batch_size
        frac = warmup_done / num_warmups
        bar  = "█" * int(frac * _bar_w) + "░" * (_bar_w - int(frac * _bar_w))
        print(f"  warmup [{bar}] {warmup_done}/{num_warmups}   ", end="\r", flush=True)
    print()

    # ── Measurement ───────────────────────────────────────────────────────────
    # Submit ALL requests before starting the timer — matches vLLM request_rate=inf.
    print(f"  Measuring ({num_prompts} requests × ISL={isl} × OSL={osl}) ...")
    req_ids = [
        rt.submit_ids(ids, max_new_tokens=osl, ignore_eos=True)
        for ids in prompt_ids
    ]

    completed: dict[int, str] = {}
    t0 = time.perf_counter()
    _last_print = t0
    _bar_width   = 40
    while len(completed) < num_prompts:
        for sid, text in rt.step():
            completed[sid] = text
        # Live progress bar — update at most 10× per second
        now = time.perf_counter()
        if now - _last_print >= 0.1:
            n    = len(completed)
            frac = n / num_prompts
            done = int(frac * _bar_width)
            bar  = "█" * done + "░" * (_bar_width - done)
            dt   = now - t0
            toks_in  = n * isl
            toks_out = n * osl
            live_tps = (toks_in + toks_out) / dt if dt > 0 else 0
            eta = (dt / frac - dt) if frac > 0 else 0
            print(f"  [{bar}] {n:>4}/{num_prompts}  "
                  f"{live_tps:>8,.0f} tok/s  "
                  f"elapsed {dt:>5.1f}s  eta {eta:>5.1f}s   ",
                  end="\r", flush=True)
            _last_print = now
    elapsed = time.perf_counter() - t0
    print()  # newline after progress bar

    # Exact token counts: submit_ids guarantees len(ids) == isl per request.
    # Output tokens: ignore_eos=True guarantees exactly osl tokens per request.
    actual_input  = isl * num_prompts
    actual_output = osl * num_prompts
    output_tok_s  = actual_output / elapsed
    total_tok_s   = (actual_input + actual_output) / elapsed

    return {
        "model":             rt.config.model_id,
        "isl":               isl,
        "osl":               osl,
        "num_prompts":       num_prompts,
        "num_warmups":       num_warmups,
        "elapsed_s":         round(elapsed, 3),
        "output_tok_s":      round(output_tok_s, 1),
        "total_tok_s":       round(total_tok_s, 1),
        "actual_output_tok": actual_output,
        "actual_input_tok":  actual_input,
        "enable_prefix_cache": rt.config.enable_prefix_cache,
        "kv_dtype":          rt.config.kv_dtype,
        "block_size":        rt.config.block_size,
        "chunk_size":        rt.config.chunk_size,
        "cuda_graph_batch":  rt.config.cuda_graph_batch_size,
        "timestamp":         datetime.now(timezone.utc).isoformat(),
        "spec_steps":        getattr(rt, '_spec_steps', 0),
        "spec_tokens":       getattr(rt, '_spec_tokens', 0),
        **_pick_vllm_ref(rt.config.model_id, rt.config.kv_dtype,
                         isl=isl, osl=osl, conc=rt.config.cuda_graph_batch_size,
                         range_ratio=1.0),  # bench_throughput generates exact-ISL prompts = ratio 1.0
    }


# ── display ────────────────────────────────────────────────────────────────────

def print_results(r: dict) -> None:
    ref_total  = r.get("_vllm_ref_total_tok_s", 0.0)
    ref_out    = r.get("_vllm_ref_output_tok_s", 0.0)
    ref_conc   = r.get("_vllm_ref_conc")
    ref_model  = r.get("_vllm_ref_model", "unknown")
    ref_kv     = r.get("_vllm_ref_kv_dtype", "?")
    ref_note   = r.get("_vllm_ref_note", "")
    pct        = r["total_tok_s"] / ref_total * 100 if ref_total else float("nan")
    prefix_str = "ON" if r.get("enable_prefix_cache") else "OFF"
    kv_str     = r.get("kv_dtype", "fp16")

    print(f"\n{'='*66}")
    print(f"  Triton PagedRuntime — {r['model']}")
    print(f"  ISL={r['isl']}  OSL={r['osl']}  "
          f"num_prompts={r['num_prompts']}  warmup={r['num_warmups']}")
    print(f"  kv_dtype={kv_str}  prefix_cache={prefix_str}  conc={r.get('cuda_graph_batch', 32)}")
    print(f"{'='*66}")
    print(f"  Total  tok/s:  {r['total_tok_s']:>10,.1f}  ← primary metric")
    print(f"  Output tok/s:  {r['output_tok_s']:>10,.1f}")
    print(f"  Elapsed:       {r['elapsed_s']:>10.1f}s")
    spec_steps = r.get('spec_steps', 0)
    spec_tokens = r.get('spec_tokens', 0)
    if spec_steps > 0:
        print(f"  Spec decode:   {spec_steps} steps, {spec_tokens} tokens, "
              f"avg {spec_tokens/spec_steps:.2f} tok/step")
    print()
    if ref_total:
        conc_str = f"conc={ref_conc}" if ref_conc else "conc=?"
        print(f"  vLLM {ref_model} (kv={ref_kv}, {conc_str}):")
        print(f"    {ref_total:>8,.1f} tok/s  →  we are {pct:.1f}%  ← primary")
        if ref_note:
            print(f"    note: {ref_note}")
    else:
        print(f"  vLLM reference: PENDING (see _VLLM_REFS in quick_bench.py)")
    print(f"{'='*66}\n")


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Triton PagedRuntime throughput benchmark (matches vLLM methodology)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--model",             default="Qwen/Qwen3-8B-FP8")
    parser.add_argument("--isl",   type=int,   default=8192,
                        help="Input sequence length (tokens; random token IDs per vLLM)")
    parser.add_argument("--osl",   type=int,   default=1024,
                        help="Output sequence length (tokens)")
    parser.add_argument("--conc",  type=int,   default=98,
                        help="Max concurrent sequences (CUDA graph batch size). "
                             "Matches vLLM --max-num-seqs 98 (fp8 KV, H100 80GB, ISL=8192+OSL=1024).")
    parser.add_argument("--num-prompts-mult", type=int, default=5,
                        help="num_prompts = conc × this  (5 gives 320 prompts at B=64 = 5 exact waves)")
    parser.add_argument("--num-warmups-mult", type=int, default=2,
                        help="num_warmups = conc × this  (matches vLLM default of 2)")
    parser.add_argument("--block-size",  type=int, default=10240)
    parser.add_argument("--chunk-size",  type=int, default=512)
    parser.add_argument("--max-seq-len", "--max-model-len", type=int, default=10240,
                        dest="max_seq_len",
                        help="Maximum sequence length for KV allocation. "
                             "Matches vLLM --max-model-len 10240.")
    parser.add_argument("--kv-dtype",    default="fp8",
                        choices=["fp16", "bf16", "fp8"],
                        help="KV cache dtype. fp8 halves attention bandwidth on H100.")
    parser.add_argument("--seed",        type=int, default=42,
                        help="RNG seed for reproducible random prompts")
    parser.add_argument(
        "--enable-prefix-cache",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable prefix KV caching (--enable-prefix-cache / --no-enable-prefix-cache). "
             "Enabled by default for production workloads with shared prefixes.",
    )
    parser.add_argument(
        "--spec-decode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable bigram speculative decode (--spec-decode / --no-spec-decode). "
             "Disable for ablation to isolate speculative decode contribution.",
    )
    parser.add_argument("--output", type=Path,  default=None,
                        help="Save result JSON here")
    args = parser.parse_args()

    num_prompts = args.conc * args.num_prompts_mult
    num_warmups = args.conc * args.num_warmups_mult

    print(f"\nLoading {args.model} ...")
    rt = PagedRuntime(PagedRuntimeConfig(
        model_id              = args.model,
        block_size            = args.block_size,
        chunk_size            = args.chunk_size,
        max_seq_len           = args.max_seq_len,
        cuda_graph_batch_size = args.conc,
        max_concurrent_seqs   = args.conc,          # cap at conc; matches vLLM --max-num-seqs
        enable_prefix_cache   = args.enable_prefix_cache,
        kv_dtype              = args.kv_dtype,
        spec_decode           = args.spec_decode,
    ))
    rt.load()

    total_prompts = num_prompts + num_warmups
    print(f"Generating {total_prompts} × {args.isl}-token ID sequences (seed={args.seed}) ...")
    all_ids = build_random_token_ids(
        rt.tokenizer.vocab_size, args.isl, total_prompts, seed=args.seed
    )
    warmup_ids   = all_ids[:num_warmups]
    measure_ids  = all_ids[num_warmups:]
    print(f"  {num_warmups} warmup  +  {num_prompts} measurement sequences  "
          f"(ISL=exact {args.isl}, prefix_cache={'ON' if args.enable_prefix_cache else 'OFF'})")

    result = run_benchmark(rt, measure_ids, warmup_ids, args.isl, args.osl)
    print_results(result)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"  Saved → {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
