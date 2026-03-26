"""
Scripts module for minGPT.
Contains training and generation scripts.
"""

from .train import train_model
from .generate import generate_text

__all__ = ['train_model', 'generate_text']
