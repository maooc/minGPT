import argparse
import os
import sys

import torch
from torch.utils.data import Dataset

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import set_seed, setup_logging, CfgNode as CN


class CharDataset(Dataset):
    def __init__(self, config, data):
        self.config = config
        chars = sorted(list(set(data)))
        data_size, vocab_size = len(data), len(chars)
        print(f'data has {data_size} characters, {vocab_size} unique.')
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
        chunk = self.data[idx:idx + self.config.block_size + 1]
        dix = [self.stoi[s] for s in chunk]
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y


def get_config():
    C = CN()
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/chargpt'
    C.data = CN()
    C.data.block_size = 128
    C.model = GPT.get_default_config()
    C.model.model_type = 'gpt-mini'
    C.trainer = Trainer.get_default_config()
    C.trainer.learning_rate = 5e-4
    return C


def main():
    parser = argparse.ArgumentParser(description='Train a character-level GPT model')
    parser.add_argument('--dataset', type=str, default='input.txt',
                        help='Path to the training data file (default: input.txt)')
    parser.add_argument('--work_dir', type=str, default='./out/chargpt',
                        help='Directory to save checkpoints and logs')
    parser.add_argument('--model_type', type=str, default='gpt-mini',
                        choices=['gpt-nano', 'gpt-micro', 'gpt-mini', 'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'],
                        help='Model architecture type')
    parser.add_argument('--block_size', type=int, default=128,
                        help='Context window size')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=5e-4,
                        help='Learning rate')
    parser.add_argument('--max_iters', type=int, default=1000,
                        help='Maximum number of training iterations')
    parser.add_argument('--seed', type=int, default=3407,
                        help='Random seed')
    parser.add_argument('--save_every', type=int, default=500,
                        help='Save checkpoint every N iterations')
    parser.add_argument('--sample_every', type=int, default=100,
                        help='Generate sample every N iterations')
    parser.add_argument('--sample_prompt', type=str, default='The ',
                        help='Prompt for sample generation')
    parser.add_argument('--sample_length', type=int, default=200,
                        help='Number of characters to generate in samples')
    parser.add_argument('--num_workers', type=int, default=4,
                        help='Number of data loader workers')
    
    args = parser.parse_args()
    
    config = get_config()
    config.system.seed = args.seed
    config.system.work_dir = args.work_dir
    config.data.block_size = args.block_size
    config.model.model_type = args.model_type
    config.trainer.learning_rate = args.learning_rate
    config.trainer.batch_size = args.batch_size
    config.trainer.max_iters = args.max_iters
    config.trainer.num_workers = args.num_workers
    
    print("=" * 50)
    print("minGPT Training Configuration")
    print("=" * 50)
    print(f"Dataset: {args.dataset}")
    print(f"Model type: {args.model_type}")
    print(f"Block size: {args.block_size}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Max iterations: {args.max_iters}")
    print(f"Work directory: {args.work_dir}")
    print("=" * 50)
    
    setup_logging(config)
    set_seed(config.system.seed)
    
    if not os.path.exists(args.dataset):
        print(f"Error: Dataset file '{args.dataset}' not found!")
        print("Creating a sample dataset for demonstration...")
        sample_text = """
        To be, or not to be, that is the question:
        Whether 'tis nobler in the mind to suffer
        The slings and arrows of outrageous fortune,
        Or to take arms against a sea of troubles
        And by opposing end them. To die: to sleep;
        No more; and by a sleep to say we end
        The heart-ache and the thousand natural shocks
        That flesh is heir to, 'tis a consummation
        Devoutly to be wish'd. To die, to sleep;
        To sleep: perchance to dream: ay, there's the rub;
        For in that sleep of death what dreams may come
        When we have shuffled off this mortal coil,
        Must give us pause: there's the respect
        That makes calamity of so long life;
        """ * 100
        with open(args.dataset, 'w') as f:
            f.write(sample_text)
        print(f"Created sample dataset: {args.dataset}")
    
    print(f"\nLoading dataset from {args.dataset}...")
    text = open(args.dataset, 'r', encoding='utf-8').read()
    train_dataset = CharDataset(config.data, text)
    
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    
    print(f"\nInitializing model...")
    model = GPT(config.model)
    
    trainer = Trainer(config.trainer, model, train_dataset)
    
    sample_prompt_tokens = None
    if args.sample_prompt:
        sample_prompt_tokens = torch.tensor(
            [[train_dataset.stoi.get(c, 0) for c in args.sample_prompt]],
            dtype=torch.long
        )
    
    def batch_end_callback(trainer):
        if trainer.iter_num % 10 == 0:
            print(f"iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}, "
                  f"time {trainer.iter_dt * 1000:.2f}ms")
        
        if args.sample_every > 0 and trainer.iter_num % args.sample_every == 0:
            model.eval()
            with torch.no_grad():
                if sample_prompt_tokens is not None:
                    x = sample_prompt_tokens.to(trainer.device)
                else:
                    x = torch.zeros(1, 1, dtype=torch.long, device=trainer.device)
                
                y = model.generate(x, args.sample_length, temperature=1.0, do_sample=True, top_k=10)[0]
                completion = ''.join([train_dataset.itos[int(i)] for i in y])
                print(f"\n--- Sample at iter {trainer.iter_num} ---")
                print(completion)
                print("---\n")
            model.train()
        
        if trainer.iter_num % args.save_every == 0:
            print(f"Saving checkpoint at iteration {trainer.iter_num}...")
            ckpt_path = os.path.join(config.system.work_dir, f"model_iter_{trainer.iter_num}.pt")
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_config': {
                    'vocab_size': config.model.vocab_size,
                    'block_size': config.model.block_size,
                    'model_type': config.model.model_type,
                    'n_layer': config.model.n_layer,
                    'n_head': config.model.n_head,
                    'n_embd': config.model.n_embd,
                },
                'vocab': {
                    'stoi': train_dataset.stoi,
                    'itos': train_dataset.itos,
                },
                'training_info': {
                    'iter_num': trainer.iter_num,
                    'loss': trainer.loss.item(),
                }
            }, ckpt_path)
    
    trainer.set_callback('on_batch_end', batch_end_callback)
    
    print("\nStarting training...")
    print("=" * 50)
    trainer.run()
    
    final_path = os.path.join(config.system.work_dir, "model.pt")
    torch.save({
        'model_state_dict': model.state_dict(),
        'model_config': {
            'vocab_size': config.model.vocab_size,
            'block_size': config.model.block_size,
            'model_type': config.model.model_type,
            'n_layer': config.model.n_layer,
            'n_head': config.model.n_head,
            'n_embd': config.model.n_embd,
        },
        'vocab': {
            'stoi': train_dataset.stoi,
            'itos': train_dataset.itos,
        },
        'training_info': {
            'iter_num': trainer.iter_num,
            'final_loss': trainer.loss.item() if hasattr(trainer, 'loss') else None,
        }
    }, final_path)
    print(f"\nTraining completed! Model saved to {final_path}")
    print(f"  - Vocab size: {config.model.vocab_size}")
    print(f"  - Block size: {config.model.block_size}")
    print(f"  - Model type: {config.model.model_type}")


if __name__ == '__main__':
    main()
