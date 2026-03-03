# benchmarks/

## Scripts

### `diff_benchmarks.py` — canonical comparison (use this)

Runs **both** engines (vLLM and ours) under identical conditions:
- Our engine via `inference/server.py` (HTTP server mode)
- vLLM via `vllm serve` + `benchmark_serving.py`
- Cache key covers all parameters; vLLM is only re-run when something changes

**Use this for any number you will report, commit, or compare.**

```bash
# Full canonical run (ISL=8192, OSL=1024, conc=88)
python benchmarks/diff_benchmarks.py \
    --config /path/to/qwen3-8b-fp8.yaml

# Ablation: disable speculative decoding on our side
python benchmarks/diff_benchmarks.py \
    --config /path/to/qwen3-8b-fp8.yaml --no-spec-decode

# Real dataset instead of random tokens (reduces spec-decode acceptance rate)
python benchmarks/diff_benchmarks.py \
    --config /path/to/qwen3-8b-fp8.yaml \
    --dataset-name sharegpt \
    --dataset-path /path/to/ShareGPT_V3_unfiltered_cleaned_split.json

# Quick smoke-test parameters
python benchmarks/diff_benchmarks.py \
    --config /path/to/qwen3-8b-fp8.yaml --isl 512 --osl 128 --conc 16
```

---

### `quick_bench.py` — SPOT CHECKS ONLY, not for headline numbers

Runs our engine **in-process** (no HTTP overhead) and compares against a
**cached** vLLM reference.  Faster than `diff_benchmarks.py` but **not a
fair comparison**: our engine runs without server overhead while the vLLM
reference was measured in server mode.

Used by `ralph --quick` for fast directional feedback during iteration.
**Never use these numbers as official results.**

```bash
python benchmarks/quick_bench.py --isl 512 --osl 128 --num-prompts-mult 4
```

---

## Directories

| Directory | Contents |
|-----------|----------|
| `results/` | Historical per-iteration result JSON files and ralph output (`_ralph_latest*.json`) |
| `archive/` | Old experimental benchmark scripts no longer in use |

## Files

| File | Description |
|------|-------------|
| `vllm_result_cache.json` | Cached vLLM benchmark results, keyed by SHA-256 of all parameters. Populated automatically by `diff_benchmarks.py` on cache miss. |
