import time
import os
import sys
from dataclasses import dataclass
from typing import Optional, Callable, Dict, Any, List
from collections import defaultdict

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import create_dataloader


@dataclass
class TrainerConfig:
    device: str = 'auto'
    num_workers: int = 4
    max_iters: Optional[int] = None
    batch_size: int = 64
    learning_rate: float = 3e-4
    betas: tuple = (0.9, 0.95)
    weight_decay: float = 0.1
    grad_norm_clip: float = 1.0
    use_compile: bool = False
    compile_mode: str = 'default'

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> 'TrainerConfig':
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    def to_dict(self) -> Dict[str, Any]:
        return {
            'device': self.device,
            'num_workers': self.num_workers,
            'max_iters': self.max_iters,
            'batch_size': self.batch_size,
            'learning_rate': self.learning_rate,
            'betas': self.betas,
            'weight_decay': self.weight_decay,
            'grad_norm_clip': self.grad_norm_clip,
            'use_compile': self.use_compile,
            'compile_mode': self.compile_mode,
        }


class Trainer:
    def __init__(
        self,
        config: TrainerConfig,
        model: nn.Module,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
    ):
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.optimizer: Optional[torch.optim.Optimizer] = None
        self.callbacks: Dict[str, List[Callable]] = defaultdict(list)

        if config.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device

        if self.device == 'cuda' and torch.cuda.is_available():
            if torch.cuda.get_device_capability()[0] >= 8:
                torch.set_float32_matmul_precision('high')

        self.model = self.model.to(self.device)
        print(f"running on device {self.device}")

        if config.use_compile and hasattr(torch, 'compile'):
            print(f"Compiling model with torch.compile (mode={config.compile_mode})...")
            self.model = torch.compile(self.model, mode=config.compile_mode)

        self.iter_num = 0
        self.iter_time = 0.0
        self.iter_dt = 0.0
        self.loss = 0.0
        self.best_loss = float('inf')

    def add_callback(self, event: str, callback: Callable):
        self.callbacks[event].append(callback)

    def set_callback(self, event: str, callback: Callable):
        self.callbacks[event] = [callback]

    def trigger_callbacks(self, event: str):
        for callback in self.callbacks.get(event, []):
            callback(self)

    def setup_optimizer(self):
        self.optimizer = self.model.configure_optimizers(
            weight_decay=self.config.weight_decay,
            learning_rate=self.config.learning_rate,
            betas=self.config.betas,
        )

    def train_step(self, batch: tuple) -> float:
        x, y = batch
        x, y = x.to(self.device), y.to(self.device)

        logits, loss = self.model(x, y)

        self.model.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_norm_clip)
        self.optimizer.step()

        return loss.item()

    def validate(self, num_batches: int = 10) -> float:
        if self.eval_dataset is None:
            return 0.0

        self.model.eval()
        total_loss = 0.0

        eval_loader = create_dataloader(
            self.eval_dataset,
            batch_size=self.config.batch_size,
            num_workers=0,
            shuffle=False,
        )

        with torch.no_grad():
            for i, batch in enumerate(eval_loader):
                if i >= num_batches:
                    break
                x, y = batch
                x, y = x.to(self.device), y.to(self.device)
                _, loss = self.model(x, y)
                total_loss += loss.item()

        self.model.train()
        return total_loss / num_batches

    def run(self):
        self.setup_optimizer()

        train_loader = create_dataloader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            num_workers=self.config.num_workers,
            shuffle=True,
        )

        self.model.train()
        self.iter_num = 0
        self.iter_time = time.time()
        data_iter = iter(train_loader)

        while True:
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)

            self.loss = self.train_step(batch)

            self.trigger_callbacks('on_batch_end')
            self.iter_num += 1

            tnow = time.time()
            self.iter_dt = tnow - self.iter_time
            self.iter_time = tnow

            if self.config.max_iters is not None and self.iter_num >= self.config.max_iters:
                break

        self.trigger_callbacks('on_train_end')

    @torch.no_grad()
    def generate(
        self,
        prompt_tokens: Optional[torch.Tensor] = None,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Generate tokens using the model.
        
        Args:
            prompt_tokens: Input token tensor of shape (batch_size, seq_len) or (seq_len,)
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature
            do_sample: Whether to sample or use greedy decoding
            top_k: Top-k sampling parameter
            
        Returns:
            Generated token tensor including the prompt
        """
        self.model.eval()
        
        if prompt_tokens is None:
            prompt_tokens = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        elif prompt_tokens.dim() == 1:
            prompt_tokens = prompt_tokens.unsqueeze(0)
        
        prompt_tokens = prompt_tokens.to(self.device)
        
        output = self.model.generate(
            prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k,
        )
        
        self.model.train()
        return output

    def generate_text(
        self,
        prompt: str,
        tokenizer,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        do_sample: bool = True,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Generate text using the model with a string prompt.
        
        Args:
            prompt: Input text string
            tokenizer: Tokenizer object with encode/decode methods
            max_new_tokens: Number of new tokens to generate
            temperature: Sampling temperature
            do_sample: Whether to sample or use greedy decoding
            top_k: Top-k sampling parameter
            
        Returns:
            Generated text string including the prompt
        """
        prompt_tokens = tokenizer.encode(prompt)
        if not isinstance(prompt_tokens, torch.Tensor):
            prompt_tokens = torch.tensor(prompt_tokens, dtype=torch.long)
        
        output_tokens = self.generate(
            prompt_tokens=prompt_tokens,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=do_sample,
            top_k=top_k,
        )
        
        return tokenizer.decode(output_tokens[0])

    def save_checkpoint(self, path: str, extra_info: Optional[Dict] = None):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        self.model.save_checkpoint(path, optimizer=self.optimizer, extra_info=extra_info)

    def load_checkpoint(self, path: str):
        model, optimizer_state, extra_info = type(self.model).load_checkpoint(path, self.device)
        self.model = model.to(self.device)
        if optimizer_state is not None and self.optimizer is not None:
            self.optimizer.load_state_dict(optimizer_state)
        return extra_info

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: str,
        device: str = 'auto',
    ) -> 'Trainer':
        """
        Load a Trainer from a checkpoint file.
        
        Args:
            checkpoint_path: Path to the checkpoint file
            device: Device to load the model on ('auto', 'cpu', 'cuda')
            
        Returns:
            Trainer instance with loaded model
        """
        import sys
        import os
        sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from models import GPT
        
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        model, optimizer_state, extra_info = GPT.load_checkpoint(checkpoint_path, device)
        
        config = TrainerConfig(device=device)
        trainer = cls.__new__(cls)
        trainer.config = config
        trainer.model = model.to(device)
        trainer.optimizer = None
        trainer.train_dataset = None
        trainer.eval_dataset = None
        trainer.callbacks = defaultdict(list)
        trainer.device = device
        trainer.iter_num = extra_info.get('iter_num', 0)
        trainer.loss = extra_info.get('loss', 0.0)
        trainer.best_loss = extra_info.get('best_loss', float('inf'))
        trainer.iter_time = 0.0
        trainer.iter_dt = 0.0
        
        return trainer
