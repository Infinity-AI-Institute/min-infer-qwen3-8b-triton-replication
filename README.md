# min-infer-qwen3-8b-triton — Replication Package

A from-scratch Triton/Python inference engine for **Qwen3-8B-FP8** on a single
NVIDIA H100 80GB. This repo lets you independently verify our throughput and
correctness claims against vLLM 0.13.0.

## Results

### Throughput (total tok/s)

| Workload | vLLM 0.13.0 | Ours (PagedRuntime) | Delta |
|----------|-------------|---------------------|-------|
| **Prefill-heavy** (ISL=8192, OSL=1024) | 19,977 | **23,156** | **+15.9%** |
| **Decode-heavy** (ISL=1024, OSL=8192) | 5,018 | **6,718** | **+33.9%** |

All benchmarks: `random_range_ratio=0.5`, concurrency=88, fp8 KV cache,
prefix caching OFF, H100 80GB SXM5, `--no-spec-decode`.

### Correctness (MMLU generative, 150 questions)

| Subject | vLLM | Ours | Delta |
|---------|------|------|-------|
| abstract_algebra | 24% | 20% | -4% |
| anatomy | 44% | 40% | -4% |
| college_computer_science | 60% | 52% | -8% |
| high_school_physics | 40% | 48% | +8% |
| philosophy | 56% | 56% | +0% |
| us_foreign_policy | 68% | 68% | +0% |
| **Overall (macro avg)** | **49%** | **47%** | **-1%** |

Both engines produce statistically equivalent accuracy (within noise).
Evaluated with [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness)
using thinking mode + greedy decoding.

---

## Quick Start

**Requirements**: NVIDIA H100 80GB SXM5, CUDA >= 12.4, Python >= 3.10.

```bash
# 1. Clone and setup (installs deps, clones InferenceX, checks GPU)
git clone <this-repo-url>
cd min-infer-qwen3-8b-triton
bash setup.sh

# 2. Set env vars (setup.sh prints the exact paths for your system)
export DG_JIT_NVCC_COMPILER=/usr/local/cuda/bin/nvcc
export CUDA_HOME=/usr/local/cuda

# 3. Run the benchmark
python benchmarks/diff_benchmarks.py \
    --config config/qwen3-8b-fp8.yaml \
    --no-spec-decode \
    --random-range-ratio 0.5
```

That's it. The script runs vLLM first, then our engine, and prints a
side-by-side comparison table.

### Decode-heavy workload

```bash
python benchmarks/diff_benchmarks.py \
    --config config/qwen3-8b-fp8.yaml \
    --no-spec-decode \
    --random-range-ratio 0.5 \
    --isl 1024 --osl 8192
```

### With correctness check

```bash
python benchmarks/diff_benchmarks.py \
    --config config/qwen3-8b-fp8.yaml \
    --no-spec-decode \
    --random-range-ratio 0.5 \
    --correctness
```

Adds ~10-15 min to run 150 MMLU questions on both engines via
[lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness).
Expected: both engines score ~45-55% (equivalent within noise).

### Try it interactively

```bash
python chat_cli.py              # launches server + chat REPL
python chat_cli.py --no-think   # disable thinking mode
```

---

## What `setup.sh` Does

1. Checks for an NVIDIA GPU with >= 80GB memory
2. Finds `nvcc` and sets `CUDA_HOME` / `DG_JIT_NVCC_COMPILER`
3. `pip install`s all Python dependencies (including `vllm==0.13.0`)
4. Clones [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) at
   pinned commit `8559d78` as a sibling directory (benchmark harness)
5. Verifies PyTorch can see the GPU

If you prefer to manage dependencies yourself, see the manual setup in
[Software Requirements](#software-requirements) below.

---

## What to Expect

First run (~15-20 min):
- Model weights download from HuggingFace (~16GB)
- DeepGEMM JIT kernel compilation (~2-5 min)
- Triton kernel compilation (~1-2 min)
- CUDA graph capture (~30s)
- vLLM benchmark (~5 min)
- Our engine benchmark (~3-5 min)

Subsequent runs (~5-8 min):
- Compilation is cached
- vLLM result is cached (use `--ignore-vllm-cache` to force a fresh run)

Expected output on H100 80GB SXM5 (prefill-heavy, ISL=8192 OSL=1024):
- **Our engine**: ~23,000-23,200 total tok/s
- **vLLM 0.13.0**: ~19,900-20,100 total tok/s
- **Delta**: +15-16%

Decode-heavy workload (ISL=1024 OSL=8192):
- **Our engine**: ~6,700 total tok/s
- **vLLM 0.13.0**: ~5,000 total tok/s
- **Delta**: +33-34%

---

## Software Requirements

Only needed if you're not using `setup.sh`:

- Python >= 3.10, PyTorch >= 2.4, Triton >= 3.0
- CUDA >= 12.4 (12.9 recommended), NVCC
- `pip install torch triton transformers safetensors huggingface_hub numpy`
- `pip install flashinfer-python deep-gemm`
- `pip install fastapi 'uvicorn[standard]' orjson tqdm aiohttp`
- `pip install vllm==0.13.0`
- Clone [InferenceX](https://github.com/SemiAnalysisAI/InferenceX) at commit
  `8559d78` as a sibling directory

---

## CLI Flags

| Flag | Default | Description |
|------|---------|-------------|
| `--config` | `config/qwen3-8b-fp8.yaml` | Model + vLLM config YAML |
| `--isl` | 8192 | Input sequence length |
| `--osl` | 1024 | Output sequence length |
| `--conc` | 88 (from config) | Concurrency (max batch size) |
| `--no-spec-decode` | off | Disable speculative decoding |
| `--random-range-ratio` | 0.5 | ISL/OSL variance (0.5 = uniform [half, full]) |
| `--ignore-vllm-cache` | off | Force fresh vLLM baseline run |
| `--correctness` | off | Run MMLU correctness check after throughput (requires `lm-eval`) |
| `--correctness-limit` | 150 | Number of MMLU questions for correctness check |
| `--no-server-mode` | off | In-process benchmark (no HTTP server) |
| `--bench-serving` | `../InferenceX/.../benchmark_serving.py` | Path to benchmark script |

---

## Repo Structure

```
chat_cli.py                     # Interactive chat REPL
setup.sh                        # One-command setup
config/qwen3-8b-fp8.yaml       # Canonical benchmark config
benchmarks/
  diff_benchmarks.py            # Side-by-side vLLM vs ours (main entry point)
  quick_bench.py                # In-process benchmark (our engine only)
  vllm_result_cache.json        # Cached vLLM results
inference/                      # Core inference engine
  paged_runtime.py              # Main runtime: CUDA graphs, FA3, multi-step decode
  paged_scheduler.py            # Chunked prefill scheduler
  model_loader.py               # Weight loading from HuggingFace
  server.py                     # OpenAI-compatible HTTP server
  kernels/                      # Triton/CUDA kernels
    flash_attn.py               # FA3 prefill+decode, fused QKV+RoPE+KV-write
    fp8_gemm.py                 # FP8 GEMM dispatch (DeepGEMM/CUTLASS)
    mlp_swiglu.py               # Fused SiLU-Mul kernels
    rmsnorm.py                  # RMSNorm + fp8 quantization
    ...
  models/
    qwen_paged.py               # Optimized Qwen3 model
```
