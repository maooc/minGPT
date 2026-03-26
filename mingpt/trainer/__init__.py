"""
Trainer module for minGPT.
Contains training loop, optimization, and checkpoint management.
"""

from .trainer import Trainer
from .config import TrainConfig

__all__ = ['Trainer', 'TrainConfig']
