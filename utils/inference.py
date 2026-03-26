import os
import sys
import torch
from typing import Optional, Union, List
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models import GPT, GPTConfig
from utils import get_device


class GPTGenerator:
    def __init__(
        self,
        checkpoint_path: str,
        device: str = 'auto',
    ):
        self.device = get_device(device)
        self.model, _, _ = GPT.load_checkpoint(checkpoint_path, self.device)
        self.model.eval()
        self.block_size = self.model.block_size

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Union[List[int], torch.Tensor],
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: Optional[int] = None,
        top_p: float = 1.0,
    ) -> torch.Tensor:
        if isinstance(prompt_tokens, list):
            x = torch.tensor(prompt_tokens, dtype=torch.long).unsqueeze(0)
        else:
            if prompt_tokens.dim() == 1:
                x = prompt_tokens.unsqueeze(0)
            else:
                x = prompt_tokens

        x = x.to(self.device)

        output = self.model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k,
        )

        return output

    @classmethod
    def from_pretrained(cls, model_type: str, device: str = 'auto') -> 'GPTGenerator':
        model = GPT.from_pretrained(model_type)
        device = get_device(device)
        model = model.to(device)
        model.eval()

        instance = cls.__new__(cls)
        instance.device = device
        instance.model = model
        instance.block_size = model.block_size
        return instance


class TextGenerator:
    def __init__(
        self,
        checkpoint_path: str,
        vocab: dict,
        device: str = 'auto',
    ):
        self.generator = GPTGenerator(checkpoint_path, device)
        self.stoi = vocab['stoi']
        self.itos = vocab['itos']

    def encode(self, text: str) -> List[int]:
        return [self.stoi.get(c, 0) for c in text]

    def decode(self, tokens: Union[List[int], torch.Tensor]) -> str:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join([self.itos.get(i, '') for i in tokens])

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: Optional[int] = None,
    ) -> str:
        prompt_tokens = self.encode(prompt)
        output_tokens = self.generator.generate(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k,
        )
        return self.decode(output_tokens[0])

    @classmethod
    def from_dataset(cls, checkpoint_path: str, dataset, device: str = 'auto') -> 'TextGenerator':
        vocab = {
            'stoi': dataset.stoi,
            'itos': dataset.itos,
        }
        return cls(checkpoint_path, vocab, device)
