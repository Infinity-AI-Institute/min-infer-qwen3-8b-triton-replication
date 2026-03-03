#!/usr/bin/env python3
"""
diff_benchmarks.py — Side-by-side vLLM (InferenceX) vs Triton PagedRuntime.

Runs both engines with identical parameters and prints a comparison table.

vLLM results are cached in a JSON file.  Cache key = SHA-256 of ALL benchmark
parameters.  A cache HIT requires every single parameter to match exactly —
changing anything (conc, isl, osl, kv_dtype, prefix_cache, num_prompts_mult,
max_model_len, gpu_memory_utilization, …) produces a different key and forces
a live vLLM run.

Run order (GPU safe):
  1. If vLLM cache MISS → run vLLM server (subprocess) first, server exits →
     GPU freed, then run our engine in-process.
  2. If vLLM cache HIT  → skip vLLM, run our engine only.

Usage:
    python benchmarks/diff_benchmarks.py \\
        --config config/qwen3-8b-fp8.yaml

    # Override concurrency / lengths:
    python benchmarks/diff_benchmarks.py \\
        --config .../qwen3-8b-fp8.yaml --isl 8192 --osl 1024 --conc 88

    # Force fresh vLLM run (ignore cache):
    python benchmarks/diff_benchmarks.py --config ... --ignore-vllm-cache

    # Quick smoke-test:
    python benchmarks/diff_benchmarks.py --config ... --isl 512 --osl 128 --conc 16
"""
from __future__ import annotations

import os
# Use NVCC 12.9 for DeepGEMM JIT kernel compilation (better H100 code generation).
# Must be set before deep_gemm is imported via PagedRuntime (lazy init).
if not os.environ.get("DG_JIT_NVCC_COMPILER"):
    _nvcc_129 = "/usr/local/cuda-12.9/bin/nvcc"
    if os.path.exists(_nvcc_129):
        os.environ["DG_JIT_NVCC_COMPILER"] = _nvcc_129
        os.environ["CUDA_HOME"] = "/usr/local/cuda-12.9"

import argparse
import gc
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

# ── paths ────────────────────────────────────────────────────────────────────

_SCRIPT_DIR    = Path(__file__).resolve().parent
_REPO          = _SCRIPT_DIR.parent
sys.path.insert(0, str(_REPO))

DEFAULT_CONFIG = _REPO / "config" / "qwen3-8b-fp8.yaml"
DEFAULT_BENCH  = Path("/home/ubuntu/InferenceX/utils/bench_serving/benchmark_serving.py")
DEFAULT_CACHE  = _SCRIPT_DIR / "vllm_result_cache.json"
SERVER_TIMEOUT = 600  # seconds to wait for vLLM /health


# ── simple YAML config loading ───────────────────────────────────────────────

def _strip_inline_comment(raw: str) -> str:
    """Strip # comments outside of quoted strings."""
    in_single = in_double = escaped = False
    out = []
    for ch in raw:
        if ch == "\\" and in_double:
            escaped = not escaped; out.append(ch); continue
        if ch == "'" and not in_double: in_single = not in_single
        elif ch == '"' and not in_single:
            if escaped: escaped = False
            else: in_double = not in_double
        if ch == "#" and not in_single and not in_double: break
        out.append(ch)
        if escaped and ch != "\\": escaped = False
    return "".join(out)


def _parse_scalar(raw: str):
    value = _strip_inline_comment(raw).strip()
    if not value: return ""
    if (value[0] == value[-1]) and value.startswith(("'", '"')): value = value[1:-1]
    lowered = value.lower()
    if lowered == "true": return True
    if lowered == "false": return False
    try: return int(value)
    except ValueError: pass
    try: return float(value)
    except ValueError: pass
    return value


def _load_config(path: Path) -> dict:
    """Parse a simple 2-level YAML config (same format as Infinity configs)."""
    data: dict = {}
    current = None
    with open(path, encoding="utf-8") as f:
        for raw in f:
            line = raw.rstrip("\n")
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if line.startswith("  "):
                if current is None:
                    raise ValueError(f"Unexpected indentation: {line}")
                key, sep, value = stripped.partition(":")
                if not sep:
                    raise ValueError(f"Invalid line: {line}")
                data[current][key] = {} if value.strip() == "" else _parse_scalar(value)
            else:
                key, sep, value = line.partition(":")
                if not sep:
                    raise ValueError(f"Invalid line: {line}")
                if value.strip() == "":
                    data[key] = {}
                    current = key
                else:
                    data[key] = _parse_scalar(value)
                    current = None
    return data


def _build_vllm_args_from_yaml(vllm_section: dict) -> list[str]:
    """Convert vllm: YAML section → flat CLI args (mirrors config_loader.py)."""
    args: list[str] = []
    for key, value in vllm_section.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
            # False → omitted (same as config_loader.py)
        else:
            args.append(flag)
            args.append(str(value))
    return args


# ── dataset args helper ──────────────────────────────────────────────────────

def _dataset_args(params: dict) -> list[str]:
    """Return benchmark_serving.py dataset CLI args from params.

    random (default):
        --dataset-name random --random-input-len ISL --random-output-len OSL
        --random-range-ratio RATIO

    real dataset (e.g. ShareGPT):
        --dataset-name sharegpt --dataset-path PATH
        (ISL/OSL filtering handled by benchmark_serving.py internally)
    """
    name = params.get("dataset_name", "random")
    if name == "random":
        return [
            "--dataset-name",       "random",
            "--random-input-len",   str(params["isl"]),
            "--random-output-len",  str(params["osl"]),
            "--random-range-ratio", str(params["random_range_ratio"]),
        ]
    args = ["--dataset-name", name]
    if params.get("dataset_path"):
        args += ["--dataset-path", str(params["dataset_path"])]
    return args


# ── cache ─────────────────────────────────────────────────────────────────────

def _make_cache_key(params: dict) -> str:
    """SHA-256 of all params sorted; any param difference → different key."""
    blob = json.dumps(params, sort_keys=True, ensure_ascii=True)
    return hashlib.sha256(blob.encode()).hexdigest()


def _load_cache(cache_file: Path) -> dict:
    if cache_file.exists():
        try:
            with open(cache_file, encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_cache(cache_file: Path, cache: dict) -> None:
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


# ── GPU preflight ─────────────────────────────────────────────────────────────

def _check_gpu_free() -> bool:
    """Return True if GPU is free (no compute processes)."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            pids = [p.strip() for p in out.splitlines() if p.strip()]
            print(f"  WARNING: GPU in use (PIDs: {' '.join(pids)})")
            return False
        return True
    except FileNotFoundError:
        return True  # nvidia-smi unavailable; proceed


# ── vLLM run ─────────────────────────────────────────────────────────────────

def _wait_for_health(base_url: str, proc: subprocess.Popen,
                     label: str = "server") -> bool:
    health_url = f"{base_url}/health"
    start = time.monotonic()
    last_print = start
    while True:
        elapsed = time.monotonic() - start
        if elapsed >= SERVER_TIMEOUT:
            print(f"\n  ERROR: {label} not healthy after {SERVER_TIMEOUT}s")
            return False
        if proc.poll() is not None:
            print(f"\n  ERROR: {label} exited early (rc={proc.returncode})")
            return False
        try:
            with urllib.request.urlopen(health_url, timeout=5) as r:
                if r.status == 200:
                    print(f"\n  {label} healthy in {elapsed:.0f}s")
                    return True
        except Exception:
            pass
        if time.monotonic() - last_print >= 10:
            print(f"  Waiting for {label}... {elapsed:.0f}s", flush=True)
            last_print = time.monotonic()
        time.sleep(5)


def _launch_server(cmd: list[str], env: dict, log_path: Path, port: int,
                   label: str = "Server") -> subprocess.Popen:
    """Start a server subprocess and wait for /health.  Returns Popen."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n  {label} cmd:\n  $ {' '.join(cmd)}")
    print(f"  Log: {log_path}")
    with open(log_path, "w") as fh:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    base_url = f"http://0.0.0.0:{port}"
    print(f"  {label} PID {proc.pid} — waiting for /health ...")
    if not _wait_for_health(base_url, proc, label=label):
        _stop_proc(proc)
        raise RuntimeError(f"{label} failed to start; see {log_path}")
    return proc


def _stop_proc(proc: subprocess.Popen) -> None:
    """Gracefully terminate a server subprocess."""
    if proc and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


def _run_infx_benchmark(
    *,
    base_url: str,
    served_model: str,
    bench_serving: Path,
    params: dict,
    result_dir: Path,
    result_fn: str = "bench.json",
) -> tuple[dict, list[str]]:
    """Run InferenceX benchmark_serving.py against an already-running server.

    Returns (result_dict, bench_cmd).
    """
    conc        = params["conc"]
    num_prompts = conc * params["num_prompts_mult"]
    num_warmups = conc * params["num_warmups_mult"]

    bench_cmd = [
        sys.executable, str(bench_serving),
        "--backend",           "vllm",
        "--model",             served_model,
        "--base-url",          base_url,
        *_dataset_args(params),
        "--num-prompts",       str(num_prompts),
        "--max-concurrency",   str(conc),
        "--num-warmups",       str(num_warmups),
        "--request-rate",      "inf",
        "--ignore-eos",
        "--save-result",
        "--result-dir",        str(result_dir),
        "--result-filename",   result_fn,
        "--percentile-metrics", "ttft,tpot,itl,e2el",
        "--metric-percentiles", "50,90,99",
    ]

    print(f"\n  benchmark_serving.py cmd:\n  $ {' '.join(bench_cmd)}\n")
    subprocess.run(bench_cmd, check=False)

    result_path = result_dir / result_fn
    if not result_path.exists():
        raise RuntimeError(f"Benchmark result missing: {result_path}")

    with open(result_path, encoding="utf-8") as f:
        return json.load(f), bench_cmd


def run_vllm_benchmark(
    *,
    model_path: str,
    served_model: str,
    vllm_server_args: list[str],
    env_section: dict,
    bench_serving: Path,
    params: dict,
    port: int,
    result_dir: Path,
) -> dict:
    """Start vLLM server, run InferenceX benchmark, shut down, return result."""
    base_url   = f"http://0.0.0.0:{port}"
    result_dir.mkdir(parents=True, exist_ok=True)
    server_log = result_dir / "vllm_server.log"

    server_cmd = [
        "vllm", "serve", model_path,
        "--host", "0.0.0.0", "--port", str(port),
        *vllm_server_args,
    ]
    env = {**os.environ, **{k: str(v) for k, v in env_section.items()}}
    proc = _launch_server(server_cmd, env, server_log, port, "vLLM")

    try:
        result, bench_cmd = _run_infx_benchmark(
            base_url=base_url, served_model=served_model,
            bench_serving=bench_serving, params=params,
            result_dir=result_dir, result_fn="vllm_bench.json",
        )
        result["_vllm_server_cmd"] = server_cmd
        result["_bench_cmd"]       = bench_cmd
        return result
    finally:
        _stop_proc(proc)


# ── our engine (server mode) ──────────────────────────────────────────────────

_SERVER_SCRIPT = _REPO / "inference" / "server.py"


def _build_ours_server_cmd(
    model_path: str, served_model: str, params: dict, port: int,
    spec_decode: bool = True,
    enable_thinking: bool = False,
) -> list[str]:
    """Build our inference server CLI command."""
    conc = params["conc"]
    return [
        sys.executable, str(_SERVER_SCRIPT),
        "--model",                  model_path,
        "--served-model-name",      served_model,
        "--host",                   "0.0.0.0",
        "--port",                   str(port),
        "--max-num-seqs",           str(conc),
        "--max-model-len",          str(params["max_model_len"]),
        "--kv-cache-dtype",         params["kv_dtype"],
        "--block-size",             str(params["block_size"]),
        "--chunk-size",             str(params["chunk_size"]),
        *(["--enable-prefix-caching"] if params["enable_prefix_caching"] else []),
        "--spec-decode" if spec_decode else "--no-spec-decode",
        *(["--enable-thinking"] if enable_thinking else []),
    ]


def run_ours_server_benchmark(
    *,
    model_path: str,
    served_model: str,
    bench_serving: Path,
    params: dict,
    port: int,
    result_dir: Path,
    spec_decode: bool = True,
) -> dict:
    """Start our HTTP server, run benchmark_serving.py against it, return result."""
    base_url   = f"http://0.0.0.0:{port}"
    result_dir.mkdir(parents=True, exist_ok=True)
    server_log = result_dir / "ours_server.log"

    server_cmd = _build_ours_server_cmd(model_path, served_model, params, port, spec_decode)
    proc = _launch_server(server_cmd, {**os.environ}, server_log, port, "Our server")

    try:
        result, bench_cmd = _run_infx_benchmark(
            base_url=base_url, served_model=served_model,
            bench_serving=bench_serving, params=params,
            result_dir=result_dir, result_fn="ours_bench.json",
        )
        result["_server_cmd"] = server_cmd
        result["_bench_cmd"]  = bench_cmd
        return result
    finally:
        _stop_proc(proc)


# ── our engine (in-process) ───────────────────────────────────────────────────

def _build_variable_requests(
    vocab_size: int, isl: int, osl: int, n: int,
    range_ratio: float, seed: int = 42,
) -> list[tuple[list[int], int]]:
    """Generate n (token_ids, max_new_tokens) pairs matching vLLM benchmark semantics.

    vLLM samples uniformly over [int(target * range_ratio), target], so:
      range_ratio=1.0 → exactly target length (no variance)
      range_ratio=0.5 → uniform over [target/2, target]
      range_ratio=0.0 → uniform over [1, target]  (maximum variance)
    """
    rng = np.random.default_rng(seed)
    requests = []
    for _ in range(n):
        lo_isl = max(1, int(isl * range_ratio))
        lo_osl = max(1, int(osl * range_ratio))
        actual_isl = int(rng.integers(lo_isl, isl + 1))
        actual_osl = int(rng.integers(lo_osl, osl + 1))
        token_ids = rng.integers(0, vocab_size, size=actual_isl).tolist()
        requests.append((token_ids, actual_osl))
    return requests


def run_ours_benchmark(params: dict, spec_decode: bool = True) -> dict:
    """In-process PagedRuntime benchmark."""
    from inference.paged_runtime import PagedRuntime, PagedRuntimeConfig  # noqa: PLC0415

    isl          = params["isl"]
    osl          = params["osl"]
    conc         = params["conc"]
    num_prompts  = conc * params["num_prompts_mult"]
    num_warmups  = conc * params["num_warmups_mult"]
    seed         = params.get("seed", 42)
    range_ratio  = params.get("random_range_ratio", 1.0)

    print(f"\n  Loading {params['model']} ...")
    rt = PagedRuntime(PagedRuntimeConfig(
        model_id              = params["model"],
        block_size            = params.get("block_size", 128),
        chunk_size            = params.get("chunk_size", 512),
        max_seq_len           = params["max_model_len"],
        cuda_graph_batch_size = conc,
        max_concurrent_seqs   = conc,
        enable_prefix_cache   = params["enable_prefix_caching"],
        kv_dtype              = params["kv_dtype"],
        spec_decode           = spec_decode,
    ))
    rt.load()

    total_seqs = num_prompts + num_warmups
    print(f"  Generating {total_seqs} requests "
          f"(isl={isl}, osl={osl}, range_ratio={range_ratio}, seed={seed}) ...")
    all_requests   = _build_variable_requests(
        rt.tokenizer.vocab_size, isl, osl, total_seqs, range_ratio, seed=seed,
    )
    warmup_requests = all_requests[:num_warmups]
    bench_requests  = all_requests[num_warmups:]

    # ── warmup ────────────────────────────────────────────────────────────────
    print(f"  Warming up ({num_warmups} requests, max_new_tokens=16) ...")
    batch = min(32, num_warmups)
    wi = 0
    for i in range(0, num_warmups, batch):
        sz   = min(batch, num_warmups - i)
        wids = set()
        for _ in range(sz):
            token_ids, _ = warmup_requests[wi]
            wids.add(rt.submit_ids(token_ids, max_new_tokens=16, ignore_eos=True))
            wi += 1
        done: set[int] = set()
        while done != wids:
            for sid, _ in rt.step():
                if sid in wids:
                    done.add(sid)

    # ── measurement ───────────────────────────────────────────────────────────
    print(f"  Measuring ({num_prompts} req × ISL~{isl} OSL~{osl} range={range_ratio}) ...")
    seq_input_tokens:  dict[int, int] = {}
    seq_output_tokens: dict[int, int] = {}
    req_ids = []
    for token_ids, actual_osl in bench_requests:
        sid = rt.submit_ids(token_ids, max_new_tokens=actual_osl, ignore_eos=True)
        seq_input_tokens[sid]  = len(token_ids)
        seq_output_tokens[sid] = actual_osl
        req_ids.append(sid)

    completed: dict[int, str] = {}
    t0         = time.perf_counter()
    last_print = t0
    BAR        = 40
    while len(completed) < num_prompts:
        for sid, text in rt.step():
            completed[sid] = text
        now = time.perf_counter()
        if now - last_print >= 0.1:
            n    = len(completed)
            frac = n / num_prompts
            bar  = "█" * int(frac * BAR) + "░" * (BAR - int(frac * BAR))
            dt   = now - t0
            done_toks = sum(seq_input_tokens[s] + seq_output_tokens[s]
                            for s in completed if s in seq_input_tokens)
            tps  = done_toks / dt if dt > 0 else 0
            eta  = (dt / frac - dt) if frac > 0 else 0
            print(f"  [{bar}] {n:>4}/{num_prompts}  {tps:>8,.0f} tok/s  "
                  f"{dt:.1f}s  eta {eta:.1f}s   ", end="\r", flush=True)
            last_print = now
    elapsed = time.perf_counter() - t0
    print()

    total_input  = sum(seq_input_tokens[s]  for s in req_ids)
    total_output = sum(seq_output_tokens[s] for s in req_ids)

    result = {
        "model":                    params["model"],
        "isl":                      isl,
        "osl":                      osl,
        "random_range_ratio":       range_ratio,
        "avg_input_len":            round(total_input  / num_prompts, 1),
        "avg_output_len":           round(total_output / num_prompts, 1),
        "num_prompts":              num_prompts,
        "num_warmups":              num_warmups,
        "conc":                     conc,
        "elapsed_s":                round(elapsed, 3),
        "output_throughput":        round(total_output / elapsed, 1),
        "total_token_throughput":   round((total_input + total_output) / elapsed, 1),
        "kv_dtype":                 params["kv_dtype"],
        "enable_prefix_caching":    params["enable_prefix_caching"],
        "timestamp":                datetime.now(timezone.utc).isoformat(),
    }

    # Free VRAM so vLLM can start if needed afterwards
    del rt
    gc.collect()
    torch.cuda.empty_cache()
    return result


# ── diff display ─────────────────────────────────────────────────────────────

def _pct(ours: float, ref: float) -> str:
    if not ref:
        return ""
    d = (ours / ref - 1) * 100
    return f"{'+' if d >= 0 else ''}{d:.1f}%"


def _ms(r: dict, key: str) -> str:
    v = r.get(key)
    return f"{v:.1f}ms" if v is not None else "n/a"


def print_diff(
    vllm_r: dict,
    ours_r: dict,
    params: dict,
    vllm_cache_hit: bool,
    cache_entry_ts: str | None,
) -> None:
    W   = 76
    sep = "─" * (W - 2)

    vllm_total = vllm_r.get("total_token_throughput", 0.0)
    ours_total = ours_r.get("total_token_throughput", 0.0)
    vllm_out   = vllm_r.get("output_throughput", 0.0)
    ours_out   = ours_r.get("output_throughput", 0.0)

    # InferenceX stores elapsed as "duration" (seconds); our in-process as "elapsed_s"
    vllm_elapsed = vllm_r.get("duration", None)
    ours_elapsed = ours_r.get("elapsed_s", ours_r.get("duration", None))

    prefix_str = "ON" if params["enable_prefix_caching"] else "OFF"
    vllm_src   = (f"cached  ({cache_entry_ts})" if vllm_cache_hit
                  else f"live run  ({vllm_r.get('timestamp', '?')})")
    ours_src   = f"live run  ({ours_r.get('timestamp', '?')})"

    print(f"\n{'=' * W}")
    print(f"  diff_benchmarks — {params['model']}")
    print(f"  {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}")
    print(f"{'=' * W}")

    print(f"\n  Parameters (identical for both engines)")
    print(f"  {sep}")
    print(f"  {'Model':<26} {params['model']}")
    ours_avg_isl = ours_r.get("avg_input_len")
    ours_avg_osl = ours_r.get("avg_output_len")
    isl_str = (f"{params['isl']} (avg {ours_avg_isl:.0f})" if ours_avg_isl and ours_avg_isl != params["isl"]
               else str(params["isl"]))
    osl_str = (f"{params['osl']} (avg {ours_avg_osl:.0f})" if ours_avg_osl and ours_avg_osl != params["osl"]
               else str(params["osl"]))
    print(f"  {'ISL / OSL':<26} {isl_str} / {osl_str} tokens")
    print(f"  {'Concurrency (conc)':<26} {params['conc']}")
    print(f"  {'KV dtype':<26} {params['kv_dtype']}")
    print(f"  {'Prefix cache':<26} {prefix_str}")
    print(f"  {'Range ratio':<26} {params['random_range_ratio']}")
    print(f"  {'Num prompts':<26} {params['conc'] * params['num_prompts_mult']}"
          f"  (conc × {params['num_prompts_mult']})")
    print(f"  {'Num warmups':<26} {params['conc'] * params['num_warmups_mult']}"
          f"  (conc × {params['num_warmups_mult']})")
    print(f"  {'Max model len':<26} {params['max_model_len']}")
    print(f"  {sep}")

    COL_V = 22
    COL_O = 22
    COL_D = 9

    hdr = (f"  {'Metric':<26} {'vLLM (InferenceX)':>{COL_V}}"
           f"  {'Ours (PagedRuntime)':>{COL_O}}  {'Δ':>{COL_D}}")
    div = (f"  {'─'*26} {'─'*COL_V}  {'─'*COL_O}  {'─'*COL_D}")
    print(f"\n{hdr}")
    print(div)

    def row(label, vllm_v, ours_v, fmt_v, fmt_o, show_pct=True):
        delta = _pct(ours_v, vllm_v) if (show_pct and vllm_v) else ""
        print(f"  {label:<26} {fmt_v:>{COL_V}}  {fmt_o:>{COL_O}}  {delta:>{COL_D}}")

    row("Total tok/s",
        vllm_total, ours_total,
        f"{vllm_total:,.1f}", f"{ours_total:,.1f}")
    row("Output tok/s",
        vllm_out, ours_out,
        f"{vllm_out:,.1f}", f"{ours_out:,.1f}")

    v_el = f"{vllm_elapsed:.1f}s" if vllm_elapsed is not None else "n/a"
    o_el = f"{ours_elapsed:.1f}s" if ours_elapsed is not None else "n/a"
    print(f"  {'Elapsed':<26} {v_el:>{COL_V}}  {o_el:>{COL_O}}")

    for label, key in [
        ("TTFT p50", "p50_ttft_ms"),
        ("TTFT p90", "p90_ttft_ms"),
        ("TTFT p99", "p99_ttft_ms"),
        ("TPOT p50", "p50_tpot_ms"),
        ("TPOT p99", "p99_tpot_ms"),
        ("E2EL p50", "p50_e2el_ms"),
        ("E2EL p99", "p99_e2el_ms"),
    ]:
        ours_lat = _ms(ours_r, key) if key in ours_r else "n/a"
        # Latency: lower is better → flip sign so negative % = we're faster
        delta = _pct(ours_r.get(key, 0), vllm_r.get(key, 0)) if (key in ours_r and vllm_r.get(key)) else ""
        print(f"  {label:<26} {_ms(vllm_r, key):>{COL_V}}  {ours_lat:>{COL_O}}  {delta:>{COL_D}}")

    print(div)
    print(f"  vLLM : {vllm_src}")
    print(f"  Ours : {ours_src}")
    print(f"{'=' * W}\n")


def _correctness_cache_params(model: str, served_model: str,
                               limit: int, subjects: list[str],
                               max_model_len: int, kv_dtype: str) -> dict:
    """Build params dict for correctness cache key (separate from throughput)."""
    return {
        "bench_type":    "correctness",
        "model":         model,
        "served_model":  served_model,
        "limit":         limit,
        "subjects":      sorted(subjects),
        "max_model_len": max_model_len,
        "kv_dtype":      kv_dtype,
        "enable_thinking": True,
    }


def print_correctness_diff(
    vllm_scores: list[tuple[str, float]],
    ours_scores: list[tuple[str, float]],
    threshold: float = 0.50,
) -> None:
    """Print side-by-side MMLU correctness comparison."""
    W = 76
    print(f"\n{'=' * W}")
    print(f"  MMLU Correctness Comparison")
    print(f"{'=' * W}")

    vllm_map = dict(vllm_scores)
    ours_map = dict(ours_scores)
    all_subjects = sorted(set(vllm_map) | set(ours_map))

    COL_V, COL_O, COL_D = 8, 8, 8
    hdr = f"  {'Subject':<35} {'vLLM':>{COL_V}}  {'Ours':>{COL_O}}  {'Δ':>{COL_D}}"
    div = f"  {'─' * 35} {'─' * COL_V}  {'─' * COL_O}  {'─' * COL_D}"
    print(f"\n{hdr}")
    print(div)

    for subj in all_subjects:
        v = vllm_map.get(subj)
        o = ours_map.get(subj)
        v_str = f"{v:>6.0%}" if v is not None else "   n/a"
        o_str = f"{o:>6.0%}" if o is not None else "   n/a"
        if v is not None and o is not None:
            d = (o - v) * 100
            d_str = f"{'+' if d >= 0 else ''}{d:.0f}%"
        else:
            d_str = ""
        print(f"  {subj:<35} {v_str:>{COL_V}}  {o_str:>{COL_O}}  {d_str:>{COL_D}}")

    # Macro averages
    vllm_avg = sum(a for _, a in vllm_scores) / len(vllm_scores) if vllm_scores else 0.0
    ours_avg = sum(a for _, a in ours_scores) / len(ours_scores) if ours_scores else 0.0
    d_avg = (ours_avg - vllm_avg) * 100
    print(div)
    print(f"  {'OVERALL (macro avg)':<35} {vllm_avg:>6.0%}    {ours_avg:>6.0%}  "
          f"  {'+' if d_avg >= 0 else ''}{d_avg:.0f}%")

    vllm_pass = "PASS" if vllm_avg >= threshold else "FAIL"
    ours_pass = "PASS" if ours_avg >= threshold else "FAIL"
    print(f"\n  Threshold: {threshold:.0%}  →  vLLM: {vllm_pass}  |  Ours: {ours_pass}")
    print(f"{'=' * W}\n")


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(
        description="Side-by-side vLLM (InferenceX) vs Triton PagedRuntime comparison",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument("--config", required=True, type=Path,
                    help="Infinity model config YAML (e.g. config/models/qwen3-8b-fp8.yaml)")
    ap.add_argument("--isl",  type=int, default=8192, help="Input sequence length (tokens)")
    ap.add_argument("--osl",  type=int, default=1024, help="Output sequence length (tokens)")
    ap.add_argument("--conc", type=int, default=None,
                    help="Concurrency: sets both vLLM --max-num-seqs and our cuda_graph_batch_size."
                         "  Defaults to max_num_seqs from the config YAML.")
    ap.add_argument("--kv-dtype", default="fp8", choices=["fp16", "bf16", "fp8"],
                    help="KV cache dtype (injected as --kv-cache-dtype for vLLM).")
    ap.add_argument("--enable-prefix-cache", action=argparse.BooleanOptionalAction, default=False,
                    help="Prefix KV caching ON/OFF for both engines.")
    ap.add_argument("--num-prompts-mult", type=int, default=5,
                    help="num_prompts = conc × this.")
    ap.add_argument("--num-warmups-mult", type=int, default=2,
                    help="num_warmups = conc × this.")
    ap.add_argument("--seed", type=int, default=42,
                    help="RNG seed for reproducible random prompts.")
    ap.add_argument("--random-range-ratio", type=float, default=0.5,
                    help="vLLM benchmark --random-range-ratio: controls ISL/OSL variance. "
                         "Sequences are sampled uniformly over [ISL*ratio, ISL]. "
                         "0.5 = uniform over [ISL/2, ISL] (default, matches ralph.py). "
                         "1.0 = exactly ISL/OSL (no variance). "
                         "0.0 = uniform over [1, ISL] (maximum variance).")
    ap.add_argument("--dataset-name", default="random",
                    help="Dataset for benchmark_serving.py: 'random' (default) or 'sharegpt'. "
                         "Both engines receive identical dataset args — cache key includes "
                         "dataset_name so a real-dataset run gets its own cache entry.")
    ap.add_argument("--dataset-path", type=Path, default=None,
                    help="Path to dataset file (required for non-random datasets, e.g. "
                         "ShareGPT_V3_unfiltered_cleaned_split.json).")
    ap.add_argument("--block-size",  type=int, default=10240)
    ap.add_argument("--chunk-size",  type=int, default=8192)
    ap.add_argument("--port", type=int, default=8888, help="Server port (vLLM or ours).")
    ap.add_argument("--server-mode", action=argparse.BooleanOptionalAction, default=True,
                    help="Run our engine via inference/server.py + benchmark_serving.py "
                         "(default).  Use --no-server-mode for the faster in-process path.")
    ap.add_argument("--ignore-vllm-cache", action="store_true",
                    help="Skip the cache and always run a live vLLM benchmark.")
    ap.add_argument("--cache-file", type=Path, default=DEFAULT_CACHE,
                    help="Path to the vLLM result cache JSON file.")
    ap.add_argument("--bench-serving", type=Path, default=DEFAULT_BENCH,
                    help="Path to InferenceX benchmark_serving.py.")
    ap.add_argument("--result-dir", type=Path, default=None,
                    help="Directory for vLLM server log and InferenceX output JSON.")
    ap.add_argument("--output", type=Path, default=None,
                    help="Write machine-readable summary JSON here (used by ralph.py).")
    ap.add_argument("--spec-decode", action=argparse.BooleanOptionalAction, default=True,
                    help="Enable bigram speculative decode for our engine "
                         "(--spec-decode / --no-spec-decode).  Does not affect vLLM "
                         "and is NOT included in the vLLM cache key.")
    ap.add_argument("--correctness", action="store_true",
                    help="Run MMLU correctness comparison (both engines).")
    ap.add_argument("--correctness-limit", type=int, default=25,
                    help="MMLU questions per subject (default: 25, ~150 total).")
    ap.add_argument("--correctness-threshold", type=float, default=0.50,
                    help="Minimum MMLU accuracy to pass (default: 0.50).")
    args = ap.parse_args()

    # ── validate ──────────────────────────────────────────────────────────────
    _paths_to_check = [
        (args.config, "--config"),
        # (self-contained YAML parser, no external dependency)
    ]
    if args.server_mode:
        _paths_to_check.append((args.bench_serving, "--bench-serving"))
        if not _SERVER_SCRIPT.exists():
            print(f"ERROR: inference/server.py not found: {_SERVER_SCRIPT}")
            return 1
    else:
        _paths_to_check.append((args.bench_serving, "--bench-serving"))
    for p, label in _paths_to_check:
        if not p.exists():
            print(f"ERROR: {label} not found: {p}")
            return 1

    # ── validate dataset args ─────────────────────────────────────────────────
    if args.dataset_name != "random" and args.dataset_path is None:
        print(f"ERROR: --dataset-path is required when --dataset-name={args.dataset_name!r}")
        return 1
    if args.dataset_path is not None and not args.dataset_path.exists():
        print(f"ERROR: --dataset-path not found: {args.dataset_path}")
        return 1

    # ── parse YAML ────────────────────────────────────────────────────────────
    cfg         = _load_config(args.config)
    model_path  = (cfg.get("model") or {}).get("path", "")
    if not model_path:
        print("ERROR: config missing model.path")
        return 1

    vllm_yaml: dict = cfg.get("vllm") or {}
    env_yaml:  dict = cfg.get("env")  or {}

    max_model_len    = int(vllm_yaml.get("max_model_len",       10240))
    gpu_mem_util     = float(vllm_yaml.get("gpu_memory_utilization", 0.90))
    tp_size          = int(vllm_yaml.get("tensor_parallel_size",  1))
    chunked_prefill  = bool(vllm_yaml.get("enable_chunked_prefill", False))
    mns_yaml         = int(vllm_yaml.get("max_num_seqs",         32))
    served_model     = str(vllm_yaml.get("served_model_name",    model_path))

    conc = args.conc if args.conc is not None else mns_yaml

    # ── build canonical params dict (used as cache key) ──────────────────────
    params: dict = {
        # identity
        "model":                model_path,
        "served_model":         served_model,
        # sequence shape
        "isl":                  args.isl,
        "osl":                  args.osl,
        # concurrency
        "conc":                 conc,
        # sample sizes
        "num_prompts_mult":     args.num_prompts_mult,
        "num_warmups_mult":     args.num_warmups_mult,
        "seed":                 args.seed,
        # memory / precision
        "kv_dtype":             args.kv_dtype,
        "max_model_len":        max_model_len,
        "gpu_memory_utilization": gpu_mem_util,
        "tensor_parallel_size": tp_size,
        "enable_chunked_prefill": chunked_prefill,
        "enable_prefix_caching": args.enable_prefix_cache,
        "random_range_ratio":   args.random_range_ratio,
        # dataset (affects both engines identically — included in cache key)
        "dataset_name":         args.dataset_name,
        "dataset_path":         str(args.dataset_path) if args.dataset_path else None,
        # our-engine internals (affect our result, not vLLM)
        "block_size":           args.block_size,
        "chunk_size":           args.chunk_size,
    }

    cache_key = _make_cache_key(params)

    # ── summary ───────────────────────────────────────────────────────────────
    W = 76
    print(f"\n{'=' * W}")
    print(f"  diff_benchmarks — {model_path}")
    print(f"{'=' * W}")
    print(f"  Config:          {args.config}")
    print(f"  ISL / OSL:       {args.isl} / {args.osl}")
    print(f"  Concurrency:     {conc}  (vLLM --max-num-seqs + our cuda_graph_batch_size)")
    print(f"  KV dtype:        {args.kv_dtype}")
    print(f"  Prefix cache:    {'ON' if args.enable_prefix_cache else 'OFF'}")
    if args.dataset_name == "random":
        print(f"  Dataset:         random  (range_ratio={args.random_range_ratio})")
    else:
        print(f"  Dataset:         {args.dataset_name}  ({args.dataset_path})")
    print(f"  Num prompts:     {conc * args.num_prompts_mult}  (conc × {args.num_prompts_mult})")
    print(f"  Num warmups:     {conc * args.num_warmups_mult}  (conc × {args.num_warmups_mult})")
    print(f"  Cache file:      {args.cache_file}")
    print(f"  Cache key:       {cache_key[:16]}…")
    print(f"{'=' * W}\n")

    result_dir = args.result_dir or Path(f"/tmp/diff_bench_{int(time.time())}")

    # ── vLLM: check throughput + correctness caches ───────────────────────────
    cache        = _load_cache(args.cache_file)
    vllm_result  = None
    cache_hit    = False
    cache_entry_ts: str | None = None

    need_vllm_throughput = True
    if not args.ignore_vllm_cache and cache_key in cache:
        entry = cache[cache_key]
        cache_hit    = True
        cache_entry_ts = entry.get("cached_at", "?")
        vllm_result  = entry["result"]
        need_vllm_throughput = False
        print(f"  [throughput cache HIT]  vLLM result from {cache_entry_ts}")
        print(f"                         total_tok_s = {vllm_result.get('total_token_throughput', '?')}")

    # Correctness cache (only when --correctness)
    vllm_corr_scores: list[tuple[str, float]] | None = None
    corr_cache_hit   = False
    corr_cache_ts: str | None = None
    corr_cache_key: str | None = None
    need_vllm_correctness = False

    if args.correctness:
        from correctness_bench import run_correctness, extract_scores, DEFAULT_SUBJECTS

        corr_params    = _correctness_cache_params(
            model_path, served_model, args.correctness_limit,
            DEFAULT_SUBJECTS, max_model_len, args.kv_dtype)
        corr_cache_key = _make_cache_key(corr_params)

        if not args.ignore_vllm_cache and corr_cache_key in cache:
            corr_entry       = cache[corr_cache_key]
            corr_cache_hit   = True
            corr_cache_ts    = corr_entry.get("cached_at", "?")
            vllm_corr_scores = corr_entry["result"]
            print(f"  [correctness cache HIT]  vLLM MMLU from {corr_cache_ts}")
        else:
            need_vllm_correctness = True
            print(f"  [correctness cache MISS]  Will run vLLM MMLU eval.")

    need_vllm = need_vllm_throughput or need_vllm_correctness

    if need_vllm:
        if need_vllm_throughput:
            if args.ignore_vllm_cache:
                print("\n  [--ignore-vllm-cache]  Running live vLLM benchmark.\n")
            else:
                print(f"\n  [throughput cache MISS]  Running live vLLM.\n")

        if not _check_gpu_free():
            print("  ERROR: GPU is busy.  Kill other GPU processes first.")
            return 1

        # Build vLLM server args from YAML, then override / inject controlled params
        vllm_args = _build_vllm_args_from_yaml(vllm_yaml)

        _strip = {"--kv-cache-dtype", "--max-num-seqs",
                  "--enable-prefix-caching", "--no-enable-prefix-caching",
                  "--default-chat-template-kwargs"}
        _strip_with_value = {"--kv-cache-dtype", "--max-num-seqs",
                             "--default-chat-template-kwargs"}
        filtered: list[str] = []
        skip_next = False
        for tok in vllm_args:
            if skip_next:
                skip_next = False
                continue
            if tok in _strip:
                if tok in _strip_with_value:
                    skip_next = True
                continue
            filtered.append(tok)
        vllm_args = filtered

        vllm_args.extend(["--kv-cache-dtype", params["kv_dtype"]])
        vllm_args.extend(["--max-num-seqs",   str(conc)])
        vllm_args.append("--enable-prefix-caching" if params["enable_prefix_caching"]
                         else "--no-enable-prefix-caching")
        vllm_args.append("--disable-log-requests")

        # Start vLLM server — run throughput + correctness while it's up
        base_url   = f"http://0.0.0.0:{args.port}"
        vllm_cmd   = ["vllm", "serve", model_path,
                      "--host", "0.0.0.0", "--port", str(args.port), *vllm_args]
        vllm_env   = {**os.environ, **{k: str(v) for k, v in env_yaml.items()}}
        result_dir.mkdir(parents=True, exist_ok=True)
        vllm_log   = result_dir / "vllm_server.log"

        _orig_int  = signal.getsignal(signal.SIGINT)
        _orig_term = signal.getsignal(signal.SIGTERM)
        signal.signal(signal.SIGINT,  lambda s, f: sys.exit(130))
        signal.signal(signal.SIGTERM, lambda s, f: sys.exit(1))

        proc = _launch_server(vllm_cmd, vllm_env, vllm_log, args.port, "vLLM")
        try:
            now_ts = datetime.now(timezone.utc).isoformat()

            if need_vllm_throughput:
                result, bench_cmd = _run_infx_benchmark(
                    base_url=base_url, served_model=served_model,
                    bench_serving=args.bench_serving, params=params,
                    result_dir=result_dir, result_fn="vllm_bench.json",
                )
                result["_vllm_server_cmd"] = vllm_cmd
                result["_bench_cmd"]       = bench_cmd
                vllm_result = result

                cache[cache_key] = {
                    "params": params, "result": vllm_result, "cached_at": now_ts,
                }
                _save_cache(args.cache_file, cache)
                print(f"\n  vLLM throughput cached → {args.cache_file}  (key: {cache_key[:16]}…)")

            if need_vllm_correctness:
                vllm_corr_raw    = run_correctness(
                    base_url, limit=args.correctness_limit, model_name=served_model)
                vllm_corr_scores = extract_scores(vllm_corr_raw)

                cache[corr_cache_key] = {
                    "params": corr_params, "result": vllm_corr_scores,
                    "cached_at": now_ts,
                }
                _save_cache(args.cache_file, cache)
                print(f"\n  vLLM correctness cached → {args.cache_file}  (key: {corr_cache_key[:16]}…)")

        finally:
            _stop_proc(proc)
            signal.signal(signal.SIGINT,  _orig_int)
            signal.signal(signal.SIGTERM, _orig_term)
    else:
        print()  # blank line after cache-hit messages

    # ── our engine ────────────────────────────────────────────────────────────
    print(f"\n{'─' * W}")
    if args.server_mode:
        print(f"  Running Triton PagedRuntime via HTTP server ...")
    else:
        print(f"  Running Triton PagedRuntime (in-process) ...")
    print(f"{'─' * W}")

    ours_corr_scores: list[tuple[str, float]] | None = None

    if args.server_mode:
        if args.correctness:
            # Manage server lifecycle ourselves so we can also run correctness
            base_url   = f"http://0.0.0.0:{args.port}"
            result_dir.mkdir(parents=True, exist_ok=True)
            server_log = result_dir / "ours_server.log"
            server_cmd = _build_ours_server_cmd(
                model_path, served_model, params, args.port, args.spec_decode,
                enable_thinking=True)
            proc = _launch_server(server_cmd, {**os.environ}, server_log, args.port, "Our server")
            try:
                ours_result, bench_cmd = _run_infx_benchmark(
                    base_url=base_url, served_model=served_model,
                    bench_serving=args.bench_serving, params=params,
                    result_dir=result_dir, result_fn="ours_bench.json",
                )
                ours_result["_server_cmd"] = server_cmd
                ours_result["_bench_cmd"]  = bench_cmd

                # Run correctness while our server is still up
                ours_corr_raw    = run_correctness(
                    base_url, limit=args.correctness_limit, model_name=served_model)
                ours_corr_scores = extract_scores(ours_corr_raw)
            finally:
                _stop_proc(proc)
        else:
            ours_result = run_ours_server_benchmark(
                model_path   = model_path,
                served_model = served_model,
                bench_serving = args.bench_serving,
                params       = params,
                port         = args.port,
                result_dir   = result_dir,
                spec_decode  = args.spec_decode,
            )
    else:
        ours_result = run_ours_benchmark(params, spec_decode=args.spec_decode)

    # ── throughput diff ──────────────────────────────────────────────────────
    print_diff(vllm_result, ours_result, params,
               vllm_cache_hit=cache_hit,
               cache_entry_ts=cache_entry_ts)

    # ── correctness diff ─────────────────────────────────────────────────────
    if args.correctness and vllm_corr_scores is not None and ours_corr_scores is not None:
        print_correctness_diff(vllm_corr_scores, ours_corr_scores,
                               threshold=args.correctness_threshold)

    # ── machine-readable summary (for ralph.py) ───────────────────────────────
    if args.output:
        vllm_tps  = vllm_result.get("total_token_throughput", 0.0)
        ours_tps  = ours_result.get("total_token_throughput", 0.0)
        summary = {
            "ours_total_tok_s":          ours_tps,
            "ours_output_tok_s":         ours_result.get("output_throughput", 0.0),
            "ours_elapsed_s":            ours_result.get("elapsed_s"),
            "ours_model":                ours_result.get("model"),
            "ours_kv_dtype":             ours_result.get("kv_dtype"),
            "ours_enable_prefix_caching": ours_result.get("enable_prefix_caching"),
            "ours_conc":                 ours_result.get("conc"),
            "ours_timestamp":            ours_result.get("timestamp"),
            "vllm_total_tok_s":          vllm_tps,
            "vllm_output_tok_s":         vllm_result.get("output_throughput", 0.0),
            "vllm_cache_hit":            cache_hit,
            "vllm_cached_at":            cache_entry_ts,
            "delta_pct":                 round((ours_tps / vllm_tps - 1) * 100, 3) if vllm_tps else 0.0,
            "params":                    params,
            "timestamp":                 datetime.now(timezone.utc).isoformat(),
        }
        if args.correctness:
            vllm_acc = (sum(a for _, a in vllm_corr_scores) / len(vllm_corr_scores)
                        if vllm_corr_scores else 0.0)
            ours_acc = (sum(a for _, a in ours_corr_scores) / len(ours_corr_scores)
                        if ours_corr_scores else 0.0)
            summary["vllm_mmlu_acc"]          = round(vllm_acc, 4)
            summary["ours_mmlu_acc"]          = round(ours_acc, 4)
            summary["correctness_threshold"]  = args.correctness_threshold
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"  Summary → {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
