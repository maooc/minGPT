"""
Training script for minGPT.
"""

import os
import argparse
from typing import Optional

import torch

from mingpt.models import GPT, GPTConfig, get_model_config
from mingpt.trainer import Trainer, TrainConfig
from mingpt.data import CharDataset, BPEDataset
from mingpt.configs import load_config, merge_configs
from mingpt.utils import set_seed


def load_data(config: dict):
    """
    Load training and validation data.
    
    Args:
        config: Data configuration
    
    Returns:
        Tuple of (train_dataset, val_dataset)
    """
    data_config = config['data']
    
    # Load text data
    if data_config.get('train_file'):
        with open(data_config['train_file'], 'r', encoding='utf-8') as f:
            text = f.read()
    else:
        # Use default Shakespeare dataset
        import requests
        url = 'https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt'
        text = requests.get(url).text
    
    # Split into train/val
    if data_config.get('val_file'):
        with open(data_config['val_file'], 'r', encoding='utf-8') as f:
            val_text = f.read()
        train_text = text
    else:
        val_split = data_config.get('val_split', 0.1)
        n = int(len(text) * (1 - val_split))
        train_text = text[:n]
        val_text = text[n:]
    
    # Create datasets
    tokenizer_type = data_config.get('tokenizer_type', 'char')
    block_size = config['model']['block_size']
    
    if tokenizer_type == 'char':
        train_dataset = CharDataset(train_text, block_size)
        val_dataset = CharDataset(val_text, block_size)
        # Update vocab_size in model config
        config['model']['vocab_size'] = train_dataset.vocab_size
    elif tokenizer_type == 'bpe':
        train_dataset = BPEDataset(train_text, block_size)
        val_dataset = BPEDataset(val_text, block_size)
        config['model']['vocab_size'] = 50257
    else:
        raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
    
    return train_dataset, val_dataset


def train_model(
    config_path: Optional[str] = None,
    overrides: Optional[dict] = None,
) -> str:
    """
    Train a GPT model.
    
    Args:
        config_path: Path to configuration file
        overrides: Configuration overrides
    
    Returns:
        Path to best checkpoint
    """
    # Load configuration
    if config_path:
        config = load_config(config_path)
    else:
        config = load_config('mingpt/configs/default.yaml')
    
    if overrides:
        config = merge_configs(config, overrides)
    
    # Set random seed
    set_seed(42)
    
    # Load data
    print("Loading data...")
    train_dataset, val_dataset = load_data(config)
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Val dataset size: {len(val_dataset)}")
    
    # Create model
    print("Creating model...")
    model_config = config['model']
    
    if model_config.get('model_type'):
        model_cfg = get_model_config(
            model_config['model_type'],
            vocab_size=model_config.get('vocab_size', train_dataset.vocab_size),
            block_size=model_config['block_size'],
            embd_pdrop=model_config.get('embd_pdrop', 0.1),
            resid_pdrop=model_config.get('resid_pdrop', 0.1),
            attn_pdrop=model_config.get('attn_pdrop', 0.1),
        )
    else:
        model_cfg = GPTConfig(**model_config)
    
    model = GPT(model_cfg)
    print(f"Model parameters: {model.count_parameters() / 1e6:.2f}M")
    
    # Create trainer config
    train_config = TrainConfig(**config['training'])
    
    # Create trainer
    trainer = Trainer(
        config=train_config,
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
    )
    
    # Train
    print("Starting training...")
    trainer.train()
    
    # Return path to best checkpoint
    best_checkpoint = os.path.join(train_config.checkpoint_dir, 'best_model.pt')
    return best_checkpoint


def main():
    parser = argparse.ArgumentParser(description='Train a GPT model')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--model-type', type=str, help='Model type (e.g., gpt-nano, gpt2)')
    parser.add_argument('--batch-size', type=int, help='Batch size')
    parser.add_argument('--max-iters', type=int, help='Maximum iterations')
    parser.add_argument('--learning-rate', type=float, help='Learning rate')
    parser.add_argument('--device', type=str, help='Device (cpu, cuda, auto)')
    parser.add_argument('--train-file', type=str, help='Training data file')
    parser.add_argument('--checkpoint-dir', type=str, help='Checkpoint directory')
    
    args = parser.parse_args()
    
    # Build overrides from command line args
    overrides = {}
    if args.model_type:
        overrides.setdefault('model', {})['model_type'] = args.model_type
    if args.batch_size:
        overrides.setdefault('training', {})['batch_size'] = args.batch_size
    if args.max_iters:
        overrides.setdefault('training', {})['max_iters'] = args.max_iters
    if args.learning_rate:
        overrides.setdefault('training', {})['learning_rate'] = args.learning_rate
    if args.device:
        overrides.setdefault('training', {})['device'] = args.device
    if args.train_file:
        overrides.setdefault('data', {})['train_file'] = args.train_file
    if args.checkpoint_dir:
        overrides.setdefault('training', {})['checkpoint_dir'] = args.checkpoint_dir
    
    train_model(args.config, overrides if overrides else None)


if __name__ == '__main__':
    main()
