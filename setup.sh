#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INFERX_DIR="$(dirname "$SCRIPT_DIR")/InferenceX"
INFERX_COMMIT="8559d78"

echo "=== min-infer-qwen3-8b-triton setup ==="
echo ""

# ── 1. Check GPU ──────────────────────────────────────────────────────────
if ! command -v nvidia-smi &>/dev/null; then
    echo "ERROR: nvidia-smi not found. An NVIDIA H100 80GB is required."
    exit 1
fi
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
GPU_MEM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
echo "[1/5] GPU: $GPU_NAME (${GPU_MEM} MiB)"
if [[ "$GPU_MEM" -lt 70000 ]]; then
    echo "WARNING: This benchmark requires ~80GB GPU memory. Detected ${GPU_MEM} MiB."
fi

# ── 2. Check CUDA / NVCC ─────────────────────────────────────────────────
NVCC_PATH=""
if [[ -n "${DG_JIT_NVCC_COMPILER:-}" ]] && [[ -x "$DG_JIT_NVCC_COMPILER" ]]; then
    NVCC_PATH="$DG_JIT_NVCC_COMPILER"
elif command -v nvcc &>/dev/null; then
    NVCC_PATH="$(command -v nvcc)"
elif [[ -x /usr/local/cuda/bin/nvcc ]]; then
    NVCC_PATH="/usr/local/cuda/bin/nvcc"
fi

if [[ -z "$NVCC_PATH" ]]; then
    echo "ERROR: nvcc not found. Install CUDA >= 12.4 and set CUDA_HOME."
    exit 1
fi
CUDA_VER=$("$NVCC_PATH" --version | grep -oP 'release \K[0-9.]+')
echo "[2/5] CUDA: $CUDA_VER (nvcc: $NVCC_PATH)"

# Export for DeepGEMM JIT
export DG_JIT_NVCC_COMPILER="$NVCC_PATH"
if [[ -z "${CUDA_HOME:-}" ]]; then
    export CUDA_HOME="$(dirname "$(dirname "$NVCC_PATH")")"
fi
echo "       CUDA_HOME=$CUDA_HOME"
echo "       DG_JIT_NVCC_COMPILER=$DG_JIT_NVCC_COMPILER"

# ── 3. Install Python packages ───────────────────────────────────────────
echo ""
echo "[3/5] Installing Python packages ..."
pip install -q torch triton transformers safetensors huggingface_hub numpy
pip install -q flashinfer-python deep-gemm
pip install -q fastapi 'uvicorn[standard]' orjson tqdm aiohttp
pip install -q vllm==0.13.0
pip install -q lm-eval
echo "       Done."

# ── 4. Clone InferenceX (benchmark harness) ──────────────────────────────
echo ""
if [[ -d "$INFERX_DIR" ]]; then
    echo "[4/5] InferenceX already exists at $INFERX_DIR"
    cd "$INFERX_DIR"
    CURRENT=$(git rev-parse --short HEAD 2>/dev/null || echo "unknown")
    if [[ "$CURRENT" != "$INFERX_COMMIT"* ]]; then
        echo "       WARNING: Expected commit $INFERX_COMMIT, found $CURRENT"
        echo "       Run: cd $INFERX_DIR && git checkout $INFERX_COMMIT"
    else
        echo "       Commit $INFERX_COMMIT confirmed."
    fi
    cd "$SCRIPT_DIR"
else
    echo "[4/5] Cloning InferenceX ..."
    git clone --quiet https://github.com/SemiAnalysisAI/InferenceX.git "$INFERX_DIR"
    cd "$INFERX_DIR" && git checkout --quiet "$INFERX_COMMIT"
    cd "$SCRIPT_DIR"
    echo "       Cloned to $INFERX_DIR (commit $INFERX_COMMIT)"
fi

# ── 5. Verify imports ────────────────────────────────────────────────────
echo ""
echo "[5/5] Verifying imports ..."
python -c "
import torch, triton, transformers, safetensors, fastapi, aiohttp
assert torch.cuda.is_available(), 'CUDA not available to PyTorch'
print(f'       torch={torch.__version__}  triton={triton.__version__}  GPU={torch.cuda.get_device_name(0)}')
"

echo ""
echo "=== Setup complete ==="
echo ""
echo "To run the benchmark:"
echo "  export DG_JIT_NVCC_COMPILER=$NVCC_PATH"
echo "  export CUDA_HOME=$CUDA_HOME"
echo ""
echo "  python benchmarks/diff_benchmarks.py \\"
echo "      --config config/qwen3-8b-fp8.yaml \\"
echo "      --no-spec-decode \\"
echo "      --random-range-ratio 0.5"
echo ""
echo "First run takes ~15-20 min (compilation + both benchmarks)."
echo "Subsequent runs take ~5-8 min (our engine only, vLLM result cached)."
