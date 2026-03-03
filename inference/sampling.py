"""Token sampling strategies: greedy and temperature/top-k/top-p sampling."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def sample_token(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_k: int = 1,
    top_p: float = 1.0,
) -> int:
    """Sample a single token from logits.

    Args:
        logits: Shape [1, vocab_size] or [vocab_size]. Raw logits (not softmax'd).
        temperature: Sampling temperature. 0.0 means greedy (argmax).
        top_k: Keep only top-k logits before sampling. 1 means greedy.
        top_p: Nucleus sampling cumulative probability threshold.

    Returns:
        Selected token ID as a Python int.
    """
    if logits.ndim == 2:
        logits = logits[0]
    assert logits.ndim == 1, f"Expected 1D logits, got shape {logits.shape}"

    # Greedy
    if temperature <= 0.0 or top_k == 1:
        return int(logits.argmax(dim=-1).item())

    # Temperature scaling
    scaled = logits / temperature

    # Top-k filtering
    if top_k > 0 and top_k < scaled.shape[-1]:
        topk_vals, _ = torch.topk(scaled, top_k)
        threshold = topk_vals[-1]
        scaled = torch.where(scaled >= threshold, scaled, torch.full_like(scaled, float("-inf")))

    # Top-p (nucleus) filtering
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled, descending=True)
        probs = F.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probs, dim=-1)
        # Remove tokens with cumulative probability above threshold
        mask = cumulative - probs > top_p
        sorted_logits[mask] = float("-inf")
        # Scatter back
        scaled = torch.zeros_like(scaled).scatter_(0, sorted_indices, sorted_logits)

    probs = F.softmax(scaled, dim=-1)
    token_id = torch.multinomial(probs, num_samples=1)
    return int(token_id.item())


def sample_batch(
    logits: torch.Tensor,
    temperature: float = 0.0,
) -> torch.Tensor:
    """Greedy or temperature sampling for a batch.

    Args:
        logits: [B, vocab_size] raw logits.
        temperature: 0.0 = greedy (argmax).

    Returns:
        [B] int64 token IDs on the same device as logits.
    """
    if temperature <= 0.0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(1)
