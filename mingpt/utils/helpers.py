"""
Helper utilities for minGPT.
"""

import random
import numpy as np
import torch
import torch.nn as nn


def set_seed(seed: int):
    """
    Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device: str = 'auto') -> torch.device:
    """
    Get torch device.
    
    Args:
        device: Device string ('auto', 'cpu', 'cuda', etc.)
    
    Returns:
        torch.device
    """
    if device == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(device)


def count_parameters(model: nn.Module) -> int:
    """
    Count total number of trainable parameters.
    
    Args:
        model: PyTorch model
    
    Returns:
        Number of parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def format_number(num: float, precision: int = 2) -> str:
    """
    Format large numbers (e.g., 1.5M, 2.3B).
    
    Args:
        num: Number to format
        precision: Decimal precision
    
    Returns:
        Formatted string
    """
    if num >= 1e9:
        return f"{num / 1e9:.{precision}f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.{precision}f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.{precision}f}K"
    return f"{num:.{precision}f}"


def estimate_mfu(
    model: nn.Module,
    fwdbwd_per_iter: int,
    dt: float,
    batch_size: int,
    seq_len: int,
) -> float:
    """
    Estimate model flops utilization (MFU) in A100 bfloat16 peak FLOPS.
    
    Args:
        model: GPT model
        fwdbwd_per_iter: Number of forward+backward passes per iteration
        dt: Time per iteration in seconds
        batch_size: Batch size
        seq_len: Sequence length
    
    Returns:
        MFU as a fraction
    """
    # A100 bfloat16 peak flops = 312 TFLOPS
    N = sum(p.numel() for p in model.parameters())
    L, H, Q, T = (
        model.config.n_layer,
        model.config.n_head,
        model.config.n_embd // model.config.n_head,
        seq_len,
    )
    flops_per_token = 6 * N + 12 * L * H * Q * T
    flops_per_fwdbwd = flops_per_token * T
    flops_per_iter = flops_per_fwdbwd * fwdbwd_per_iter
    flops_achieved = flops_per_iter * (1.0 / dt)
    flops_promised = 312e12  # A100 bfloat16 peak flops
    mfu = flops_achieved / flops_promised
    return mfu
