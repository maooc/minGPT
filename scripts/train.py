import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig, create_dataloader
from trainer import Trainer, TrainerConfig, LossLogger, ModelCheckpoint, SampleGenerator
from utils import load_config, set_seed, setup_logging


def parse_args():
    parser = argparse.ArgumentParser(description='Train GPT model')
    parser.add_argument('--config', type=str, default='configs/train.yaml', help='Path to config file')
    parser.add_argument('--data', type=str, default='input.txt', help='Path to training data')
    parser.add_argument('--output', type=str, default='./out/chargpt', help='Output directory')
    parser.add_argument('--max_iters', type=int, default=None, help='Maximum training iterations')
    parser.add_argument('--batch_size', type=int, default=None, help='Batch size')
    parser.add_argument('--learning_rate', type=float, default=None, help='Learning rate')
    parser.add_argument('--model_type', type=str, default=None, help='Model type preset')
    parser.add_argument('--device', type=str, default='auto', help='Device to use')
    parser.add_argument('--use_compile', action='store_true', help='Use torch.compile')
    parser.add_argument('--seed', type=int, default=3407, help='Random seed')
    return parser.parse_args()


def main():
    args = parse_args()

    set_seed(args.seed)

    if os.path.exists(args.config):
        config = load_config(args.config)
    else:
        config = {}

    data_config = config.get('data', {})
    data_config.setdefault('block_size', 128)
    data_cfg = CharDatasetConfig(**data_config)

    model_config = config.get('model', {})
    model_type = args.model_type or model_config.get('model_type', 'gpt-mini')

    trainer_config = config.get('trainer', {})
    trainer_config.setdefault('device', args.device)
    trainer_config.setdefault('max_iters', 1000)
    trainer_config.setdefault('batch_size', 64)
    trainer_config.setdefault('learning_rate', 5e-4)
    trainer_config.setdefault('use_compile', args.use_compile)

    if args.max_iters is not None:
        trainer_config['max_iters'] = args.max_iters
    if args.batch_size is not None:
        trainer_config['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        trainer_config['learning_rate'] = args.learning_rate

    trainer_cfg = TrainerConfig(**trainer_config)

    print(f"Loading data from {args.data}...")
    with open(args.data, 'r') as f:
        text = f.read()

    train_dataset = CharDataset(data_cfg, text)

    model_cfg = GPTConfig.from_preset(
        model_type,
        vocab_size=train_dataset.get_vocab_size(),
        block_size=train_dataset.get_block_size(),
    )

    if 'n_layer' in model_config:
        model_cfg.n_layer = model_config['n_layer']
    if 'n_head' in model_config:
        model_cfg.n_head = model_config['n_head']
    if 'n_embd' in model_config:
        model_cfg.n_embd = model_config['n_embd']

    print(f"Creating model: {model_type}")
    model = GPT(model_cfg)

    setup_logging(args.output, {
        'data': data_config,
        'model': model_cfg.to_dict(),
        'trainer': trainer_config,
    })

    trainer = Trainer(trainer_cfg, model, train_dataset)

    trainer.add_callback('on_batch_end', LossLogger(log_interval=10))
    trainer.add_callback('on_batch_end', ModelCheckpoint(
        save_dir=args.output,
        save_interval=500,
        save_best_only=True,
    ))
    trainer.add_callback('on_batch_end', SampleGenerator(
        dataset=train_dataset,
        save_dir=args.output,
        sample_interval=500,
        prompt="O God, O God!",
        max_new_tokens=200,
        temperature=1.0,
        do_sample=True,
        top_k=10,
    ))

    print("Starting training...")
    trainer.run()
    print("Training complete!")

    final_path = os.path.join(args.output, 'model_final.pt')
    trainer.save_checkpoint(final_path, {'iter_num': trainer.iter_num, 'loss': trainer.loss})
    print(f"Final model saved to {final_path}")


if __name__ == '__main__':
    main()
