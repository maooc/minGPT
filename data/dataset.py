import torch
from torch.utils.data import Dataset
from typing import Optional, List, Dict
from dataclasses import dataclass


@dataclass
class CharDatasetConfig:
    block_size: int = 128


class CharDataset(Dataset):
    def __init__(self, config: CharDatasetConfig, data: str):
        self.config = config
        chars = sorted(list(set(data)))
        data_size, vocab_size = len(data), len(chars)
        print(f'data has {data_size} characters, {vocab_size} unique.')

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = vocab_size
        self.data = data

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def get_block_size(self) -> int:
        return self.config.block_size

    def __len__(self) -> int:
        return len(self.data) - self.config.block_size

    def __getitem__(self, idx: int) -> tuple:
        chunk = self.data[idx:idx + self.config.block_size + 1]
        dix = [self.stoi[s] for s in chunk]
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y

    def encode(self, text: str) -> torch.Tensor:
        return torch.tensor([self.stoi[s] for s in text], dtype=torch.long)

    def decode(self, indices: torch.Tensor) -> str:
        return ''.join([self.itos[int(i)] for i in indices])


@dataclass
class TextDatasetConfig:
    block_size: int = 128
    stride: int = 128


class TextDataset(Dataset):
    def __init__(
        self,
        config: TextDatasetConfig,
        tokens: List[int],
        vocab_size: int,
    ):
        self.config = config
        self.tokens = tokens
        self.vocab_size = vocab_size

    def get_vocab_size(self) -> int:
        return self.vocab_size

    def get_block_size(self) -> int:
        return self.config.block_size

    def __len__(self) -> int:
        return max(0, (len(self.tokens) - self.config.block_size) // self.config.stride)

    def __getitem__(self, idx: int) -> tuple:
        start = idx * self.config.stride
        end = start + self.config.block_size + 1
        chunk = self.tokens[start:end]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y
