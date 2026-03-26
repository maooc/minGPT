#!/usr/bin/env python3
"""
Main entry point for minGPT.
Provides a unified CLI for training and generation.
"""

import argparse
import sys


def main():
    parser = argparse.ArgumentParser(
        description='minGPT: A minimal PyTorch implementation of GPT',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Train a model
  python main.py train --model-type gpt-nano --max-iters 1000

  # Generate text
  python main.py generate --checkpoint checkpoints/best_model.pt --prompt "Hello"

  # Run tests
  python main.py test
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Command to run')
    
    # Train command
    train_parser = subparsers.add_parser('train', help='Train a GPT model')
    train_parser.add_argument('--config', type=str, help='Path to config file')
    train_parser.add_argument('--model-type', type=str, default='gpt-nano',
                             help='Model type (gpt-nano, gpt-micro, gpt-mini, gpt2)')
    train_parser.add_argument('--batch-size', type=int, default=64, help='Batch size')
    train_parser.add_argument('--max-iters', type=int, default=1000, help='Maximum iterations')
    train_parser.add_argument('--learning-rate', type=float, default=0.001, help='Learning rate')
    train_parser.add_argument('--device', type=str, default='auto', help='Device (cpu, cuda, auto)')
    train_parser.add_argument('--train-file', type=str, help='Training data file')
    train_parser.add_argument('--checkpoint-dir', type=str, default='checkpoints', help='Checkpoint directory')
    train_parser.add_argument('--use-compile', action='store_true', help='Use torch.compile (PyTorch 2.x)')
    
    # Generate command
    gen_parser = subparsers.add_parser('generate', help='Generate text with GPT')
    gen_parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    gen_parser.add_argument('--prompt', type=str, default='', help='Input prompt')
    gen_parser.add_argument('--max-new-tokens', type=int, default=100, help='Number of tokens to generate')
    gen_parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    gen_parser.add_argument('--top-k', type=int, default=None, help='Top-k sampling')
    gen_parser.add_argument('--device', type=str, default='auto', help='Device (cpu, cuda, auto)')
    gen_parser.add_argument('--tokenizer', type=str, default='char', choices=['char', 'bpe'], help='Tokenizer type')
    
    # Test command
    test_parser = subparsers.add_parser('test', help='Run tests')
    test_parser.add_argument('--verbose', '-v', action='store_true', help='Verbose output')
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        sys.exit(1)
    
    if args.command == 'train':
        from mingpt.scripts.train import train_model
        
        overrides = {
            'model': {'model_type': args.model_type},
            'training': {
                'batch_size': args.batch_size,
                'max_iters': args.max_iters,
                'learning_rate': args.learning_rate,
                'device': args.device,
                'checkpoint_dir': args.checkpoint_dir,
                'use_compile': args.use_compile,
            },
        }
        
        if args.train_file:
            overrides['data'] = {'train_file': args.train_file}
        
        checkpoint_path = train_model(args.config, overrides)
        print(f"\nTraining complete! Best checkpoint: {checkpoint_path}")
    
    elif args.command == 'generate':
        from mingpt.scripts.generate import generate_text
        
        output = generate_text(
            checkpoint_path=args.checkpoint,
            prompt=args.prompt,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            device=args.device,
            tokenizer_type=args.tokenizer,
        )
        
        print("\n" + "="*50)
        print("Generated text:")
        print("="*50)
        print(output)
        print("="*50)
    
    elif args.command == 'test':
        import unittest
        
        loader = unittest.TestLoader()
        start_dir = 'mingpt/tests'
        suite = loader.discover(start_dir, pattern='test_*.py')
        
        runner = unittest.TextTestRunner(verbosity=2 if args.verbose else 1)
        result = runner.run(suite)
        
        sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == '__main__':
    main()
