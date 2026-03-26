import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig
from trainer import Trainer
from utils import get_device, TextGenerator


def main():
    parser = argparse.ArgumentParser(description='Generate text with trained GPT model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Model checkpoint')
    parser.add_argument('--data', type=str, default='input.txt', help='Training data for vocab')
    parser.add_argument('--prompt', type=str, default='', help='Generation prompt')
    parser.add_argument('--max_tokens', type=int, default=500, help='Max new tokens')
    parser.add_argument('--temperature', type=float, default=1.0, help='Temperature')
    parser.add_argument('--top_k', type=int, default=10, help='Top-k sampling')
    parser.add_argument('--sample', action='store_true', help='Use sampling')
    parser.add_argument('--device', type=str, default='auto', help='Device')
    parser.add_argument('--output', type=str, default=None, help='Output file')
    args = parser.parse_args()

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


if __name__ == '__main__':
    main()
