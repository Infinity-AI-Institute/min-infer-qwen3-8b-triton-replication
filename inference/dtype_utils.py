"""Dtype resolution with model config introspection and backend fallback."""
from __future__ import annotations

import torch

DTYPE_MAP: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "torch.bfloat16": torch.bfloat16,
    "torch.float16": torch.float16,
    "torch.float32": torch.float32,
}


def resolve_dtype(requested: str, model_config: dict, device: str) -> torch.dtype:
    """Resolve the compute dtype from request, model config, and device capability.

    Policy:
        1. If requested is not "auto", use that dtype directly.
        2. If "auto", read torch_dtype from model_config.
        3. Check device support for bf16; fall back to fp16, then fp32.

    Args:
        requested: "auto", "bfloat16", "float16", or "float32".
        model_config: Parsed HF model config dict.
        device: Target device string ("cuda", "cpu").

    Returns:
        Resolved torch.dtype.
    """
    if requested == "auto":
        cfg_dtype_str = str(model_config.get("torch_dtype", "float32"))
    else:
        cfg_dtype_str = requested

    target = DTYPE_MAP.get(cfg_dtype_str, torch.float32)

    # bf16 fallback: check hardware support on CUDA
    if target == torch.bfloat16 and device.startswith("cuda"):
        if torch.cuda.is_available() and not torch.cuda.is_bf16_supported():
            target = torch.float16

    # On CPU, bf16 is supported in PyTorch but slow — allow it anyway for correctness
    return target
