"""
minGPT: A minimal PyTorch implementation of GPT.

This package provides a clean, modular implementation of the GPT model
with support for training and inference.
"""

__version__ = "0.1.0"

from .models import GPT, GPTConfig, get_model_config
from .trainer import Trainer, TrainConfig
from .data import CharDataset, TextDataset, get_tokenizer

__all__ = [
    'GPT',
    'GPTConfig',
    'get_model_config',
    'Trainer',
    'TrainConfig',
    'CharDataset',
    'TextDataset',
    'get_tokenizer',
]
