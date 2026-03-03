"""Model family registry: maps HF architecture names to model adapter classes."""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from inference.models.qwen import QwenModel

# Architecture string → model class mapping
_REGISTRY: dict[str, str] = {
    "Qwen3ForCausalLM": "inference.models.qwen.QwenModel",
    "Qwen2ForCausalLM": "inference.models.qwen.QwenModel",
    "Qwen2.5ForCausalLM": "inference.models.qwen.QwenModel",
}


def get_model_class(config: dict) -> type:
    """Look up the model adapter class for the given HF config.

    Args:
        config: Parsed HF model config dict. Must contain 'architectures' key.

    Returns:
        The model class (not instantiated).

    Raises:
        ValueError: If architecture is not supported.
    """
    architectures = config.get("architectures", [])
    assert len(architectures) > 0, "Config must have 'architectures' field"

    arch = architectures[0]
    module_path = _REGISTRY.get(arch)
    if module_path is None:
        supported = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unsupported architecture '{arch}'. Supported: {supported}")

    # Lazy import to avoid circular deps
    module_name, class_name = module_path.rsplit(".", 1)
    import importlib
    mod = importlib.import_module(module_name)
    return getattr(mod, class_name)
