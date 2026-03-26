import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig
from trainer import Trainer, TrainerConfig, LossLogger, ModelCheckpoint, SampleGenerator
from utils import set_seed, setup_logging


def main():
    parser = argparse.ArgumentParser(description='Train a GPT model')
    parser.add_argument('--data', type=str, default='input.txt', help='Training data file')
    parser.add_argument('--output', type=str, default='./out/chargpt', help='Output directory')
    parser.add_argument('--model_type', type=str, default='gpt-mini', help='Model type')
    parser.add_argument('--block_size', type=int, default=128, help='Block size')
    parser.add_argument('--max_iters', type=int, default=5000, help='Max iterations')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='Learning rate')
    parser.add_argument('--device', type=str, default='auto', help='Device')
    parser.add_argument('--num_workers', type=int, default=4, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed')
    parser.add_argument('--log_interval', type=int, default=10, help='Log interval')
    parser.add_argument('--save_interval', type=int, default=500, help='Save interval')
    parser.add_argument('--sample_interval', type=int, default=500, help='Sample interval')
    parser.add_argument('--prompt', type=str, default='\n', help='Sample prompt')
    parser.add_argument('--max_tokens', type=int, default=200, help='Max tokens for sampling')
    parser.add_argument('--compile', action='store_true', help='Use torch.compile')
    args = parser.parse_args()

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


if __name__ == '__main__':
    main()
