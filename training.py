"""
Unified training script for minGPT
Supports character-level language modeling and can be extended for other tasks
"""

import os
import sys
import argparse
import json
from typing import Optional, Dict

import torch
from torch.utils.data import Dataset

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import set_seed, setup_logging, CfgNode as CN


class CharDataset(Dataset):
    """
    Character-level dataset for language modeling
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.block_size = 128
        return C

    def __init__(self, config, data: str):
        self.config = config

        chars = sorted(list(set(data)))
        data_size, vocab_size = len(data), len(chars)
        print(f'Data has {data_size} characters, {vocab_size} unique.')

        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for i, ch in enumerate(chars)}
        self.vocab_size = vocab_size
        self.data = data

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def __len__(self):
        return len(self.data) - self.config.block_size

    def __getitem__(self, idx):
        # Grab a chunk of (block_size + 1) characters from the data
        chunk = self.data[idx:idx + self.config.block_size + 1]
        # Encode every character to an integer
        dix = [self.stoi[s] for s in chunk]
        # Return as tensors
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y

    def encode(self, text: str) -> torch.Tensor:
        """Encode text to tensor"""
        return torch.tensor([self.stoi.get(c, 0) for c in text], dtype=torch.long)

    def decode(self, indices: torch.Tensor) -> str:
        """Decode tensor to text"""
        return ''.join([self.itos[int(i)] for i in indices])

    def get_vocab(self) -> Dict:
        """Get vocabulary for serialization"""
        return {
            'vocab_size': self.vocab_size,
            'itos': self.itos,
            'stoi': self.stoi,
            'type': 'char'
        }


def get_default_config():
    """Get default configuration"""
    C = CN()

    # System
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/chargpt'
    C.system.log_interval = 10
    C.system.sample_interval = 500
    C.system.save_interval = 500

    # Data
    C.data = CharDataset.get_default_config()
    C.data.block_size = 128

    # Model
    C.model = GPT.get_default_config()
    C.model.model_type = 'gpt-mini'

    # Trainer
    C.trainer = Trainer.get_default_config()
    C.trainer.learning_rate = 5e-4
    C.trainer.batch_size = 64
    C.trainer.max_iters = None  # Run indefinitely until interrupted
    C.trainer.num_workers = 4

    # Generation
    C.generation = CN()
    C.generation.prompt = "Hello, world!"
    C.generation.max_tokens = 200
    C.generation.temperature = 1.0
    C.generation.top_k = 10

    return C


def save_checkpoint(model, optimizer, iteration, loss, config, dataset, work_dir, is_final=False):
    """
    Save a complete checkpoint with all necessary information for inference
    
    Args:
        model: The GPT model
        optimizer: The optimizer (can be None for final save)
        iteration: Current training iteration
        loss: Current loss value
        config: Training configuration
        dataset: The dataset (for vocabulary)
        work_dir: Working directory to save to
        is_final: Whether this is the final checkpoint
    """
    os.makedirs(work_dir, exist_ok=True)
    
    # Prepare checkpoint data
    checkpoint = {
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'loss': loss,
        'config': config.to_dict(),
        'model_config': {
            'model_type': config.model.model_type,
            'vocab_size': dataset.vocab_size,
            'block_size': dataset.get_block_size(),
            'n_layer': model.transformer.h.__len__(),
            'n_head': model.transformer.h[0].attn.n_head if len(model.transformer.h) > 0 else None,
            'n_embd': model.transformer.wte.embedding_dim,
        },
        'vocab': dataset.get_vocab(),
    }
    
    if optimizer is not None:
        checkpoint['optimizer_state_dict'] = optimizer.state_dict()
    
    # Save numbered checkpoint
    if is_final:
        ckpt_path = os.path.join(work_dir, "model_final.pt")
    else:
        ckpt_path = os.path.join(work_dir, f"model_{iteration}.pt")
    
    torch.save(checkpoint, ckpt_path)
    print(f"Checkpoint saved to {ckpt_path}")
    
    # Also save as latest (for easy loading)
    latest_path = os.path.join(work_dir, "model.pt")
    torch.save(checkpoint, latest_path)
    print(f"Latest checkpoint saved to {latest_path}")
    
    # Save a separate state dict only file (for backward compatibility)
    state_dict_path = os.path.join(work_dir, "model_state.pt")
    torch.save(model.state_dict(), state_dict_path)
    
    # Save vocabulary as JSON for easy inspection
    vocab_path = os.path.join(work_dir, "vocab.json")
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(dataset.get_vocab(), f, ensure_ascii=False, indent=2)
    
    # Save config as JSON
    config_path = os.path.join(work_dir, "config.json")
    with open(config_path, 'w') as f:
        json.dump(config.to_dict(), f, indent=2)
    
    return ckpt_path


def train(config: CN, dataset_path: str):
    """
    Train a character-level GPT model

    Args:
        config: Configuration object
        dataset_path: Path to the text file for training
    """
    # Setup
    os.makedirs(config.system.work_dir, exist_ok=True)
    setup_logging(config)
    set_seed(config.system.seed)

    # Load dataset
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset file not found: {dataset_path}")
        print("Creating a sample dataset for testing...")
        # Create sample data
        sample_text = """
        The quick brown fox jumps over the lazy dog.
        To be or not to be, that is the question.
        All that glitters is not gold.
        A journey of a thousand miles begins with a single step.
        """ * 100
        dataset_path = './data/sample.txt'
        os.makedirs('./data', exist_ok=True)
        with open(dataset_path, 'w') as f:
            f.write(sample_text)
        print(f"Sample dataset created at: {dataset_path}")

    with open(dataset_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"Loaded {len(text)} characters from {dataset_path}")

    # Create dataset
    train_dataset = CharDataset(config.data, text)

    # Update model config based on dataset
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()

    # Create model
    model = GPT(config.model)

    # Create trainer
    trainer = Trainer(config.trainer, model, train_dataset)

    # Callback for logging and sampling
    def batch_end_callback(trainer):
        if trainer.iter_num % config.system.log_interval == 0:
            print(f"iter_dt {trainer.iter_dt * 1000:.2f}ms; "
                  f"iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}")

        if trainer.iter_num % config.system.sample_interval == 0:
            # Evaluate and generate sample
            model.eval()
            with torch.no_grad():
                # Sample from the model
                context = config.generation.prompt
                if len(context) > config.data.block_size:
                    context = context[:config.data.block_size]

                x = train_dataset.encode(context).unsqueeze(0).to(trainer.device)
                y = model.generate(
                    x,
                    config.generation.max_tokens,
                    temperature=config.generation.temperature,
                    do_sample=True,
                    top_k=config.generation.top_k
                )[0]
                completion = train_dataset.decode(y)

                print("\n" + "=" * 80)
                print("Sample generation:")
                print("-" * 80)
                print(completion)
                print("=" * 80 + "\n")

            # Save checkpoint
            if trainer.iter_num % config.system.save_interval == 0:
                print("Saving model checkpoint...")
                save_checkpoint(
                    model=model,
                    optimizer=trainer.optimizer,
                    iteration=trainer.iter_num,
                    loss=trainer.loss.item(),
                    config=config,
                    dataset=train_dataset,
                    work_dir=config.system.work_dir,
                    is_final=False
                )

            # Revert model to training mode
            model.train()

    trainer.set_callback('on_batch_end', batch_end_callback)

    # Run training
    print(f"\nStarting training...")
    print(f"Working directory: {config.system.work_dir}")
    print(f"Model type: {config.model.model_type}")
    print(f"Vocab size: {train_dataset.vocab_size}")
    print(f"Block size: {train_dataset.get_block_size()}")
    print(f"Dataset size: {len(train_dataset)} samples")
    print(f"Press Ctrl+C to stop training\n")

    def save_final_checkpoint():
        """Save final checkpoint after training completes"""
        print("\n\nSaving final checkpoint...")
        save_checkpoint(
            model=model,
            optimizer=trainer.optimizer,
            iteration=trainer.iter_num,
            loss=trainer.loss.item() if hasattr(trainer, 'loss') else 0.0,
            config=config,
            dataset=train_dataset,
            work_dir=config.system.work_dir,
            is_final=True
        )

    try:
        trainer.run()
        # Training completed normally (reached max_iters)
        save_final_checkpoint()
        print(f"\nTraining completed successfully after {trainer.iter_num} iterations.")
    except KeyboardInterrupt:
        print("\n\nTraining interrupted by user.")
        save_final_checkpoint()


def main():
    parser = argparse.ArgumentParser(description='Train a minGPT model')
    parser.add_argument('--dataset', type=str, default='input.txt',
                        help='Path to training data file (default: input.txt)')
    parser.add_argument('--work_dir', type=str, default=None,
                        help='Working directory for checkpoints')
    parser.add_argument('--model_type', type=str, default='gpt-mini',
                        choices=['gpt-nano', 'gpt-micro', 'gpt-mini', 'gpt2', 'gpt2-medium'],
                        help='Model architecture type')
    parser.add_argument('--block_size', type=int, default=128,
                        help='Context length / block size')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Training batch size')
    parser.add_argument('--learning_rate', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--max_iters', type=int, default=None,
                        help='Maximum training iterations (default: infinite)')
    parser.add_argument('--seed', type=int, default=3407,
                        help='Random seed')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')

    args = parser.parse_args()

    # Get default config
    config = get_default_config()

    # Override with command line arguments
    config.system.seed = args.seed
    if args.work_dir:
        config.system.work_dir = args.work_dir
    config.model.model_type = args.model_type
    config.data.block_size = args.block_size
    config.trainer.batch_size = args.batch_size
    config.trainer.learning_rate = args.learning_rate
    if args.max_iters:
        config.trainer.max_iters = args.max_iters

    # Print configuration
    print("=" * 80)
    print("Training Configuration:")
    print("=" * 80)
    print(config)
    print("=" * 80)

    # Start training
    train(config, args.dataset)


if __name__ == '__main__':
    main()
