"""
Sampling utilities for text generation.
"""

import torch
import torch.nn.functional as F
from typing import Optional


def sample_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """
    Top-k sampling: only consider the top k tokens.
    
    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        k: Number of top tokens to consider
    
    Returns:
        Modified logits
    """
    v, _ = torch.topk(logits, k)
    logits[logits < v[:, [-1]]] = -float('Inf')
    return logits


def sample_top_p(logits: torch.Tensor, p: float = 0.9) -> torch.Tensor:
    """
    Nucleus (top-p) sampling: sample from the smallest set of tokens
    whose cumulative probability exceeds p.
    
    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        p: Cumulative probability threshold
    
    Returns:
        Modified logits
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    
    # Remove tokens with cumulative probability above the threshold
    sorted_indices_to_remove = cumulative_probs > p
    # Keep at least one token
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0
    
    # Scatter back to original indexing
    indices_to_remove = sorted_indices_to_remove.scatter(
        1, sorted_indices, sorted_indices_to_remove
    )
    logits[indices_to_remove] = -float('Inf')
    return logits


def sample_temperature(logits: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    """
    Apply temperature scaling to logits.
    
    Args:
        logits: Logits tensor
        temperature: Temperature (lower = more deterministic)
    
    Returns:
        Scaled logits
    """
    return logits / temperature


def sample_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    do_sample: bool = True,
) -> torch.Tensor:
    """
    Sample a token from logits with various sampling strategies.
    
    Args:
        logits: Logits tensor of shape (batch_size, vocab_size)
        temperature: Sampling temperature
        top_k: If set, only sample from top k tokens
        top_p: If set, use nucleus sampling
        do_sample: If True, sample; otherwise take argmax
    
    Returns:
        Sampled token indices of shape (batch_size, 1)
    """
    # Apply temperature
    logits = sample_temperature(logits, temperature)
    
    # Apply top-k
    if top_k is not None:
        logits = sample_top_k(logits, top_k)
    
    # Apply top-p
    if top_p is not None:
        logits = sample_top_p(logits, top_p)
    
    # Sample or take argmax
    if do_sample:
        probs = F.softmax(logits, dim=-1)
        idx_next = torch.multinomial(probs, num_samples=1)
    else:
        _, idx_next = torch.topk(logits, k=1, dim=-1)
    
    return idx_next
