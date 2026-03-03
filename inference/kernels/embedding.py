"""Token embedding lookup (pure PyTorch)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def embedding(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up token embeddings.

    Args:
        input_ids: Integer token IDs, shape [B, S].
        weight: Embedding table, shape [vocab_size, hidden_size].

    Returns:
        Embedded tokens, shape [B, S, hidden_size].
    """
    assert input_ids.ndim == 2, f"input_ids must be 2D [B, S], got {input_ids.shape}"
    assert weight.ndim == 2, f"weight must be 2D [V, H], got {weight.shape}"
    return F.embedding(input_ids, weight)
