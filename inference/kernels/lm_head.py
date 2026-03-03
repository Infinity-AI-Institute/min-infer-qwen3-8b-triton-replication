"""Language model head: linear projection to vocabulary (pure PyTorch)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def lm_head(hidden: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Project hidden states to vocabulary logits.

    Args:
        hidden: Hidden states, shape [B, S, hidden_size] or [B, hidden_size].
        weight: Projection weight (or tied embedding weight), shape [vocab_size, hidden_size].

    Returns:
        Logits, shape [B, S, vocab_size] or [B, vocab_size].
    """
    assert hidden.ndim in (2, 3), f"hidden must be 2D or 3D, got {hidden.shape}"
    assert weight.ndim == 2, f"weight must be 2D [V, H], got {weight.shape}"
    assert hidden.shape[-1] == weight.shape[1], (
        f"hidden dim {hidden.shape[-1]} != weight dim {weight.shape[1]}"
    )
    return F.linear(hidden, weight)
