"""
Configuration classes for training.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple, Dict, Any


@dataclass
class TrainConfig:
    """Configuration for training."""
    
    # Device
    device: str = 'auto'  # 'auto', 'cpu', 'cuda', 'cuda:0', etc.
    
    # Data loading
    batch_size: int = 64
    num_workers: int = 4
    
    # Training
    max_iters: int = 100000
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    betas: Tuple[float, float] = (0.9, 0.95)
    grad_norm_clip: float = 1.0
    
    # Learning rate schedule
    lr_decay: bool = False
    warmup_iters: int = 2000
    lr_decay_iters: int = 100000
    min_lr: float = 3e-5
    
    # Checkpointing
    checkpoint_dir: str = 'checkpoints'
    checkpoint_interval: int = 1000
    resume_from: Optional[str] = None
    
    # Logging
    log_interval: int = 10
    eval_interval: int = 100
    
    # torch.compile (PyTorch 2.x)
    use_compile: bool = False
    compile_mode: str = 'default'  # 'default', 'reduce-overhead', 'max-autotune'
    
    # Validation
    val_iters: int = 20
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'device': self.device,
            'batch_size': self.batch_size,
            'num_workers': self.num_workers,
            'max_iters': self.max_iters,
            'learning_rate': self.learning_rate,
            'weight_decay': self.weight_decay,
            'betas': self.betas,
            'grad_norm_clip': self.grad_norm_clip,
            'lr_decay': self.lr_decay,
            'warmup_iters': self.warmup_iters,
            'lr_decay_iters': self.lr_decay_iters,
            'min_lr': self.min_lr,
            'checkpoint_dir': self.checkpoint_dir,
            'checkpoint_interval': self.checkpoint_interval,
            'resume_from': self.resume_from,
            'log_interval': self.log_interval,
            'eval_interval': self.eval_interval,
            'use_compile': self.use_compile,
            'compile_mode': self.compile_mode,
            'val_iters': self.val_iters,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TrainConfig':
        """Create from dictionary."""
        return cls(**d)
