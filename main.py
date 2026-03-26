import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig
from trainer import Trainer, TrainerConfig, LossLogger, ModelCheckpoint, SampleGenerator
from utils import set_seed, setup_logging, get_device, TextGenerator


def train(args):
    set_seed(args.seed)

    print(f"Loading data from {args.data}...")
    with open(args.data, 'r') as f:
        text = f.read()

    data_config = CharDatasetConfig(block_size=args.block_size)
    train_dataset = CharDataset(data_config, text)

    model_config = GPTConfig.from_preset(
        args.model_type,
        vocab_size=train_dataset.get_vocab_size(),
        block_size=train_dataset.get_block_size(),
    )

    print(f"Creating model: {args.model_type}")
    model = GPT(model_config)

    setup_logging(args.output, {
        'model': model_config.to_dict(),
        'block_size': args.block_size,
    })

    trainer_config = TrainerConfig(
        device=args.device,
        max_iters=args.max_iters,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        use_compile=args.compile,
    )

    trainer = Trainer(trainer_config, model, train_dataset)

    trainer.add_callback('on_batch_end', LossLogger(log_interval=args.log_interval))
    trainer.add_callback('on_batch_end', ModelCheckpoint(
        save_dir=args.output,
        save_interval=args.save_interval,
    ))
    trainer.add_callback('on_batch_end', SampleGenerator(
        dataset=train_dataset,
        save_dir=args.output,
        sample_interval=args.sample_interval,
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
    ))

    print("Starting training...")
    trainer.run()
    print("Training complete!")

    final_path = os.path.join(args.output, 'model_final.pt')
    trainer.save_checkpoint(final_path)
    print(f"Model saved to {final_path}")


def generate(args):
    device = get_device(args.device)
    print(f"Using device: {device}")

    print(f"Loading model from {args.checkpoint}...")
    model, _, _ = GPT.load_checkpoint(args.checkpoint, device)
    model.eval()

    print(f"Loading vocabulary from {args.data}...")
    with open(args.data, 'r') as f:
        text = f.read()

    dataset = CharDataset(CharDatasetConfig(block_size=model.block_size), text)

    generator = TextGenerator.from_dataset(args.checkpoint, dataset, device)

    print(f"Generating with prompt: {repr(args.prompt)}")
    output = generator.generate(
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        do_sample=args.sample,
        top_k=args.top_k,
    )

    print("\n" + "=" * 50)
    print("Generated text:")
    print("=" * 50)
    print(output)
    print("=" * 50)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(output)
        print(f"Output saved to {args.output}")


def test(args):
    import pytest
    pytest.main(['tests/', '-v'])


def main():
    parser = argparse.ArgumentParser(description='minGPT - A minimal GPT implementation')
    subparsers = parser.add_subparsers(dest='command', help='Available commands')

    train_parser = subparsers.add_parser('train', help='Train a GPT model')
    train_parser.add_argument('--data', type=str, default='input.txt', help='Training data file')
    train_parser.add_argument('--output', type=str, default='./out/chargpt', help='Output directory')
    train_parser.add_argument('--model_type', type=str, default='gpt-mini', help='Model type')
    train_parser.add_argument('--block_size', type=int, default=128, help='Block size')
    train_parser.add_argument('--max_iters', type=int, default=5000, help='Max iterations')
    train_parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    train_parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate')
    train_parser.add_argument('--device', type=str, default='auto', help='Device')
    train_parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    train_parser.add_argument('--seed', type=int, default=3407, help='Random seed')
    train_parser.add_argument('--log_interval', type=int, default=10, help='Log interval')
    train_parser.add_argument('--save_interval', type=int, default=500, help='Save interval')
    train_parser.add_argument('--sample_interval', type=int, default=500, help='Sample interval')
    train_parser.add_argument('--prompt', type=str, default='\n', help='Sample prompt')
    train_parser.add_argument('--max_tokens', type=int, default=200, help='Max tokens for sampling')
    train_parser.add_argument('--compile', action='store_true', help='Use torch.compile')

    gen_parser = subparsers.add_parser('generate', help='Generate text with trained model')
    gen_parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint')
    gen_parser.add_argument('--data', type=str, default='input.txt', help='Training data for vocab')
    gen_parser.add_argument('--prompt', type=str, default='', help='Generation prompt')
    gen_parser.add_argument('--max_tokens', type=int, default=500, help='Max new tokens')
    gen_parser.add_argument('--temperature', type=float, default=1.0, help='Temperature')
    gen_parser.add_argument('--top_k', type=int, default=10, help='Top-k sampling')
    gen_parser.add_argument('--sample', action='store_true', help='Use sampling')
    gen_parser.add_argument('--device', type=str, default='auto', help='Device')
    gen_parser.add_argument('--output', type=str, default=None, help='Output file')

    test_parser = subparsers.add_parser('test', help='Run tests')

    args = parser.parse_args()

    if args.command == 'train':
        train(args)
    elif args.command == 'generate':
        generate(args)
    elif args.command == 'test':
        test(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
