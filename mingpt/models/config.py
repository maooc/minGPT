"""
Configuration classes for GPT models.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class GPTConfig:
    """Configuration for GPT model."""
    
    # Model architecture
    vocab_size: int = 50257  # GPT-2 vocab size
    block_size: int = 1024   # Maximum sequence length
    n_layer: int = 12        # Number of transformer layers
    n_head: int = 12         # Number of attention heads
    n_embd: int = 768        # Embedding dimension
    
    # Dropout rates
    embd_pdrop: float = 0.1
    resid_pdrop: float = 0.1
    attn_pdrop: float = 0.1
    
    # Model type (optional, for predefined configs)
    model_type: Optional[str] = None
    
    def __post_init__(self):
        """Validate configuration."""
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            'vocab_size': self.vocab_size,
            'block_size': self.block_size,
            'n_layer': self.n_layer,
            'n_head': self.n_head,
            'n_embd': self.n_embd,
            'embd_pdrop': self.embd_pdrop,
            'resid_pdrop': self.resid_pdrop,
            'attn_pdrop': self.attn_pdrop,
            'model_type': self.model_type,
        }
    
    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'GPTConfig':
        """Create from dictionary."""
        return cls(**d)


# Predefined model configurations
MODEL_CONFIGS = {
    # GPT-2 family
    'gpt2': {'n_layer': 12, 'n_head': 12, 'n_embd': 768},      # 124M params
    'gpt2-medium': {'n_layer': 24, 'n_head': 16, 'n_embd': 1024},  # 350M params
    'gpt2-large': {'n_layer': 36, 'n_head': 20, 'n_embd': 1280},   # 774M params
    'gpt2-xl': {'n_layer': 48, 'n_head': 25, 'n_embd': 1600},      # 1558M params
    
    # Custom small models for experimentation
    'gpt-mini': {'n_layer': 6, 'n_head': 6, 'n_embd': 192},
    'gpt-micro': {'n_layer': 4, 'n_head': 4, 'n_embd': 128},
    'gpt-nano': {'n_layer': 3, 'n_head': 3, 'n_embd': 48},
    
    # Other models
    'openai-gpt': {'n_layer': 12, 'n_head': 12, 'n_embd': 768},  # 117M params
    'gopher-44m': {'n_layer': 8, 'n_head': 16, 'n_embd': 512},
}


def get_model_config(model_type: str, **kwargs) -> GPTConfig:
    """
    Get a predefined model configuration.
    
    Args:
        model_type: One of the predefined model types
        **kwargs: Additional config parameters to override
    
    Returns:
        GPTConfig instance
    """
    if model_type not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available: {list(MODEL_CONFIGS.keys())}")
    
    config_dict = MODEL_CONFIGS[model_type].copy()
    config_dict['model_type'] = model_type
    config_dict.update(kwargs)
    
    return GPTConfig(**config_dict)
