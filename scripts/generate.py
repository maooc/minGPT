import os
import sys
import argparse

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig
from utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description='Generate text with trained GPT model')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to model checkpoint')
    parser.add_argument('--data', type=str, default='input.txt', help='Path to training data (for vocabulary)')
    parser.add_argument('--prompt', type=str, default='', help='Prompt text for generation')
    parser.add_argument('--max_tokens', type=int, default=500, help='Maximum tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top_k', type=int, default=10, help='Top-k sampling')
    parser.add_argument('--do_sample', action='store_true', help='Use sampling instead of greedy')
    parser.add_argument('--device', type=str, default='auto', help='Device to use')
    parser.add_argument('--output', type=str, default=None, help='Output file path')
    return parser.parse_args()


def main():
    args = parse_args()

    device = get_device(args.device)
    print(f"Using device: {device}")

    print(f"Loading model from {args.checkpoint}...")
    model, optimizer_state, extra_info = GPT.load_checkpoint(args.checkpoint, device)
    model.eval()

    print(f"Loading vocabulary from {args.data}...")
    with open(args.data, 'r') as f:
        text = f.read()

    dataset = CharDataset(CharDatasetConfig(block_size=model.block_size), text)

    if args.prompt:
        prompt = args.prompt
    else:
        prompt = "\n"

    print(f"Prompt: {repr(prompt)}")

    x = dataset.encode(prompt).unsqueeze(0).to(device)

    print("Generating...")
    with torch.no_grad():
        y = model.generate(
            x,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            do_sample=args.do_sample,
            top_k=args.top_k,
        )

    generated_text = dataset.decode(y[0])

    print("\n" + "=" * 50)
    print("Generated text:")
    print("=" * 50)
    print(generated_text)
    print("=" * 50)

    if args.output:
        with open(args.output, 'w') as f:
            f.write(generated_text)
        print(f"Output saved to {args.output}")


if __name__ == '__main__':
    main()
