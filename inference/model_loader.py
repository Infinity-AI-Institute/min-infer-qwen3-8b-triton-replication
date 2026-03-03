"""Model config, tokenizer, and weight loading from HuggingFace."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.torch import load_file as safetensors_load_file
from transformers import AutoConfig, AutoTokenizer


def load_model_config(model_id: str) -> dict:
    """Load and return the model config as a plain dict.

    Tries local path first, then downloads from HuggingFace Hub.
    """
    local_path = Path(model_id)
    if local_path.is_dir() and (local_path / "config.json").exists():
        with open(local_path / "config.json", "r") as f:
            return json.load(f)

    # Download config.json from HF
    config_path = hf_hub_download(repo_id=model_id, filename="config.json")
    with open(config_path, "r") as f:
        return json.load(f)


def load_tokenizer(model_id: str) -> AutoTokenizer:
    """Load the HuggingFace tokenizer for the given model."""
    return AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)


def load_weights(model_id: str, dtype: torch.dtype, device: str) -> dict[str, torch.Tensor]:
    """Load model weights from safetensors files.

    Returns a flat dict mapping weight name → tensor, cast to the target dtype
    and moved to the target device.
    """
    local_path = Path(model_id)
    if local_path.is_dir():
        model_dir = local_path
    else:
        # Download safetensors + config
        model_dir = Path(
            snapshot_download(
                repo_id=model_id,
                allow_patterns=["*.safetensors", "*.json", "model.safetensors.index.json"],
            )
        )

    # Collect all safetensors files
    safetensors_files = sorted(model_dir.glob("*.safetensors"))
    assert len(safetensors_files) > 0, f"No .safetensors files found in {model_dir}"

    all_weights: dict[str, torch.Tensor] = {}
    for sf_path in safetensors_files:
        shard = safetensors_load_file(str(sf_path), device="cpu")
        for name, tensor in shard.items():
            if tensor.dtype == torch.float8_e4m3fn:
                all_weights[name] = tensor.to(device=device)          # keep fp8
            elif name.endswith("weight_scale_inv"):
                all_weights[name] = tensor.to(dtype=torch.float32, device=device)  # kernel needs f32
            else:
                all_weights[name] = tensor.to(dtype=dtype, device=device)  # bf16 norms/embed/lm_head

    return all_weights
