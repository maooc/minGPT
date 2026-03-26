"""
Dataset classes for minGPT.
"""

import torch
from torch.utils.data import Dataset
from typing import Optional


class CharDataset(Dataset):
    """
    Character-level dataset for training GPT models.
    """
    
    def __init__(self, data: str, block_size: int):
        """
        Args:
            data: Raw text data
            block_size: Maximum sequence length (context window)
        """
        self.block_size = block_size
        
        # Build vocabulary
        chars = sorted(list(set(data)))
        self.vocab_size = len(chars)
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        
        # Encode data
        self.data = torch.tensor([self.stoi[s] for s in data], dtype=torch.long)
    
    def __len__(self):
        return len(self.data) - self.block_size
    
    def __getitem__(self, idx):
        """
        Returns a tuple of (input_sequence, target_sequence).
        Target is input shifted by 1 position.
        """
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y
    
    def decode(self, indices: torch.Tensor) -> str:
        """Decode token indices to string."""
        if indices.dim() == 1:
            indices = indices.tolist()
        else:
            indices = indices.squeeze().tolist()
        return ''.join([self.itos[i] for i in indices])
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to token indices."""
        indices = [self.stoi.get(c, 0) for c in text]
        return torch.tensor(indices, dtype=torch.long)


class TextDataset(Dataset):
    """
    Generic text dataset that works with any tokenizer.
    """
    
    def __init__(self, data: str, block_size: int, tokenizer):
        """
        Args:
            data: Raw text data
            block_size: Maximum sequence length (context window)
            tokenizer: Tokenizer with encode method
        """
        self.block_size = block_size
        self.tokenizer = tokenizer
        
        # Encode data
        if hasattr(tokenizer, 'encode'):
            encoded = tokenizer.encode(data)
        else:
            encoded = tokenizer(data, return_tensors='pt').squeeze().tolist()
        
        self.data = torch.tensor(encoded, dtype=torch.long)
    
    def __len__(self):
        return max(0, len(self.data) - self.block_size)
    
    def __getitem__(self, idx):
        """
        Returns a tuple of (input_sequence, target_sequence).
        Target is input shifted by 1 position.
        """
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y


class BPEDataset(Dataset):
    """
    Dataset for BPE tokenized data.
    """
    
    def __init__(self, data: str, block_size: int):
        """
        Args:
            data: Raw text data
            block_size: Maximum sequence length (context window)
        """
        self.block_size = block_size
        
        # Load BPE encoder
        from mingpt.utils.bpe import get_encoder
        self.encoder = get_encoder()
        
        # Encode data
        self.data = torch.tensor(self.encoder.encode(data), dtype=torch.long)
    
    def __len__(self):
        return max(0, len(self.data) - self.block_size)
    
    def __getitem__(self, idx):
        x = self.data[idx:idx + self.block_size]
        y = self.data[idx + 1:idx + self.block_size + 1]
        return x, y
    
    def decode(self, indices: torch.Tensor) -> str:
        """Decode token indices to string."""
        if indices.dim() > 1:
            indices = indices.squeeze()
        return self.encoder.decode(indices.tolist())
