"""
Tokenizer wrapper for minGPT.
Supports both character-level and BPE tokenization.
"""

import torch
from typing import List, Union


class CharTokenizer:
    """Simple character-level tokenizer."""
    
    def __init__(self, text: str):
        # Create vocabulary from text
        chars = sorted(list(set(text)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token indices."""
        return [self.stoi.get(c, 0) for c in text]
    
    def decode(self, indices: Union[List[int], torch.Tensor]) -> str:
        """Decode token indices to text."""
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return ''.join([self.itos.get(i, '') for i in indices])
    
    def __call__(self, text: str, return_tensors: str = 'pt') -> torch.Tensor:
        """Encode and return as tensor."""
        indices = self.encode(text)
        if return_tensors == 'pt':
            return torch.tensor([indices], dtype=torch.long)
        return indices


class BPETokenizerWrapper:
    """Wrapper for minGPT's BPE tokenizer."""
    
    def __init__(self):
        from mingpt.utils.bpe import get_encoder
        self.encoder = get_encoder()
        self.vocab_size = 50257  # GPT-2 vocab size
    
    def encode(self, text: str) -> List[int]:
        """Encode text to token indices."""
        return self.encoder.encode(text)
    
    def decode(self, indices: Union[List[int], torch.Tensor]) -> str:
        """Decode token indices to text."""
        if isinstance(indices, torch.Tensor):
            indices = indices.tolist()
        return self.encoder.decode(indices)
    
    def __call__(self, text: str, return_tensors: str = 'pt') -> torch.Tensor:
        """Encode and return as tensor."""
        indices = self.encode(text)
        if return_tensors == 'pt':
            return torch.tensor([indices], dtype=torch.long)
        return indices


def get_tokenizer(tokenizer_type: str = 'char', text: str = None):
    """
    Factory function to get the appropriate tokenizer.
    
    Args:
        tokenizer_type: 'char' or 'bpe'
        text: Required for char tokenizer to build vocabulary
    
    Returns:
        Tokenizer instance
    """
    if tokenizer_type == 'char':
        if text is None:
            raise ValueError("text is required for char tokenizer")
        return CharTokenizer(text)
    elif tokenizer_type == 'bpe':
        return BPETokenizerWrapper()
    else:
        raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
