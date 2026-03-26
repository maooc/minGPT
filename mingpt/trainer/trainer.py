"""
Trainer class for minGPT.
Encapsulates training loop, validation, checkpointing, and generation.
"""

import os
import time
import json
from typing import Optional, Callable, Dict, Any
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from .config import TrainConfig


class Trainer:
    """
    Trainer class for GPT models.
    
    Features:
    - Training loop with gradient clipping
    - Learning rate scheduling (warmup + cosine decay)
    - Checkpointing (save/load)
    - Validation
    - Generation sampling during training
    - PyTorch 2.x torch.compile support
    """
    
    def __init__(
        self,
        config: TrainConfig,
        model: nn.Module,
        train_dataset: Dataset,
        val_dataset: Optional[Dataset] = None,
    ):
        """
        Initialize trainer.
        
        Args:
            config: Training configuration
            model: GPT model
            train_dataset: Training dataset
            val_dataset: Optional validation dataset
        """
        self.config = config
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        
        # Setup device
        if config.device == 'auto':
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        else:
            self.device = config.device
        
        print(f"Running on device: {self.device}")
        self.model = self.model.to(self.device)
        
        # Apply torch.compile if enabled (PyTorch 2.x)
        if config.use_compile and hasattr(torch, 'compile'):
            print(f"Compiling model with mode: {config.compile_mode}")
            self.model = torch.compile(self.model, mode=config.compile_mode)
        
        # Setup optimizer
        self.optimizer = model.configure_optimizers(config)
        
        # Training state
        self.iter_num = 0
        self.best_val_loss = float('inf')
        self.running_loss = 0.0
        
        # Create checkpoint directory
        os.makedirs(config.checkpoint_dir, exist_ok=True)
        
        # Resume from checkpoint if specified
        if config.resume_from:
            self.load_checkpoint(config.resume_from)
    
    def get_lr(self) -> float:
        """
        Get learning rate with warmup and cosine decay.
        
        Returns:
            Current learning rate
        """
        if not self.config.lr_decay:
            return self.config.learning_rate
        
        # Warmup
        if self.iter_num < self.config.warmup_iters:
            return self.config.learning_rate * self.iter_num / self.config.warmup_iters
        
        # Cosine decay
        if self.iter_num > self.config.lr_decay_iters:
            return self.config.min_lr
        
        decay_ratio = (self.iter_num - self.config.warmup_iters) / (self.config.lr_decay_iters - self.config.warmup_iters)
        assert 0 <= decay_ratio <= 1
        coeff = 0.5 * (1.0 + torch.cos(torch.tensor(decay_ratio * 3.14159)))
        return self.config.min_lr + coeff * (self.config.learning_rate - self.config.min_lr)
    
    def save_checkpoint(self, filename: Optional[str] = None) -> str:
        """
        Save training checkpoint.
        
        Args:
            filename: Optional filename, defaults to 'checkpoint_{iter_num}.pt'
        
        Returns:
            Path to saved checkpoint
        """
        if filename is None:
            filename = f'checkpoint_{self.iter_num}.pt'
        
        checkpoint_path = os.path.join(self.config.checkpoint_dir, filename)
        
        checkpoint = {
            'iter_num': self.iter_num,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': self.config.to_dict(),
        }
        
        torch.save(checkpoint, checkpoint_path)
        print(f"Checkpoint saved to {checkpoint_path}")
        return checkpoint_path
    
    def load_checkpoint(self, checkpoint_path: str) -> None:
        """
        Load training checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        print(f"Loading checkpoint from {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.iter_num = checkpoint['iter_num']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        
        print(f"Resumed from iteration {self.iter_num}")
    
    def validate(self) -> float:
        """
        Run validation.
        
        Returns:
            Average validation loss
        """
        if self.val_dataset is None:
            return 0.0
        
        self.model.eval()
        val_loader = DataLoader(
            self.val_dataset,
            batch_size=self.config.batch_size,
            shuffle=False,
            num_workers=self.config.num_workers,
        )
        
        losses = []
        for i, batch in enumerate(val_loader):
            if i >= self.config.val_iters:
                break
            
            batch = [t.to(self.device) for t in batch]
            x, y = batch
            
            with torch.no_grad():
                _, loss = self.model(x, y)
            
            losses.append(loss.item())
        
        self.model.train()
        return sum(losses) / len(losses) if losses else 0.0
    
    def generate_sample(
        self,
        prompt: str,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
    ) -> str:
        """
        Generate text sample.
        
        Args:
            prompt: Input prompt
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling
        
        Returns:
            Generated text
        """
        self.model.eval()
        
        # Encode prompt
        if hasattr(self.train_dataset, 'encode'):
            idx = self.train_dataset.encode(prompt).unsqueeze(0).to(self.device)
        else:
            idx = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        
        # Generate
        with torch.no_grad():
            generated = self.model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_k=top_k,
                do_sample=True,
            )
        
        # Decode
        if hasattr(self.train_dataset, 'decode'):
            text = self.train_dataset.decode(generated[0])
        else:
            text = str(generated[0].tolist())
        
        self.model.train()
        return text
    
    def train_step(self, batch: tuple) -> float:
        """
        Single training step.
        
        Args:
            batch: Tuple of (input, target)
        
        Returns:
            Loss value
        """
        batch = [t.to(self.device) for t in batch]
        x, y = batch
        
        # Forward pass
        logits, loss = self.model(x, y)
        
        # Backward pass
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_norm_clip)
        
        # Update
        self.optimizer.step()
        
        return loss.item()
    
    def train(self, callback: Optional[Callable] = None) -> None:
        """
        Main training loop.
        
        Args:
            callback: Optional callback function called after each iteration
        """
        # Setup dataloader with infinite sampling
        train_loader = DataLoader(
            self.train_dataset,
            batch_size=self.config.batch_size,
            shuffle=True,
            num_workers=self.config.num_workers,
            pin_memory=True if self.device == 'cuda' else False,
        )
        
        self.model.train()
        iter_time = time.time()
        data_iter = iter(train_loader)
        
        print(f"Starting training from iteration {self.iter_num}")
        
        while self.iter_num < self.config.max_iters:
            # Update learning rate
            lr = self.get_lr()
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr
            
            # Get batch
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(train_loader)
                batch = next(data_iter)
            
            # Training step
            loss = self.train_step(batch)
            self.running_loss += loss
            
            # Logging
            if self.iter_num % self.config.log_interval == 0:
                avg_loss = self.running_loss / self.config.log_interval
                dt = time.time() - iter_time
                print(f"iter {self.iter_num}: loss {avg_loss:.4f}, lr {lr:.2e}, time {dt*1000:.2f}ms")
                self.running_loss = 0.0
                iter_time = time.time()
            
            # Validation
            if self.val_dataset and self.iter_num % self.config.eval_interval == 0:
                val_loss = self.validate()
                print(f"iter {self.iter_num}: val_loss {val_loss:.4f}")
                
                # Save best model
                if val_loss < self.best_val_loss:
                    self.best_val_loss = val_loss
                    self.save_checkpoint('best_model.pt')
            
            # Checkpointing
            if self.iter_num % self.config.checkpoint_interval == 0 and self.iter_num > 0:
                self.save_checkpoint()
            
            # Callback
            if callback:
                callback(self)
            
            self.iter_num += 1
        
        # Final checkpoint
        self.save_checkpoint('final_model.pt')
        print("Training completed!")
