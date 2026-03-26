"""
Generation script for minGPT.
"""

import os
import argparse
from typing import Optional

import torch

from mingpt.models import GPT, GPTConfig
from mingpt.data import CharDataset, BPEDataset
from mingpt.utils import set_seed, get_encoder


def load_model(checkpoint_path: str, device: str = 'auto'):
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint file
        device: Device to load model on
    
    Returns:
        Loaded model
    """
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Load config
    config_dict = checkpoint.get('config', {})
    model_config_dict = config_dict.get('model', {})
    
    # Create model
    model_config = GPTConfig(**model_config_dict)
    model = GPT(model_config)
    
    # Load weights
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    return model, model_config


def generate_text(
    checkpoint_path: str,
    prompt: str = "",
    max_new_tokens: int = 100,
    temperature: float = 1.0,
    top_k: Optional[int] = None,
    top_p: Optional[float] = None,
    device: str = 'auto',
    tokenizer_type: str = 'char',
    vocab_text: Optional[str] = None,
) -> str:
    """
    Generate text from a prompt.
    
    Args:
        checkpoint_path: Path to model checkpoint
        prompt: Input prompt
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature
        top_k: Top-k sampling
        top_p: Top-p (nucleus) sampling
        device: Device to use
        tokenizer_type: Type of tokenizer ('char' or 'bpe')
        vocab_text: Text for building character vocabulary
    
    Returns:
        Generated text
    """
    set_seed(42)
    
    # Load model
    print(f"Loading model from {checkpoint_path}...")
    model, model_config = load_model(checkpoint_path, device)
    
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    # Setup tokenizer
    if tokenizer_type == 'char':
        if vocab_text is None:
            # Try to load from checkpoint directory
            vocab_path = os.path.join(os.path.dirname(checkpoint_path), 'vocab.txt')
            if os.path.exists(vocab_path):
                with open(vocab_path, 'r', encoding='utf-8') as f:
                    vocab_text = f.read()
            else:
                # Use prompt as vocab (fallback)
                vocab_text = prompt
        
        # Create char-level encoder/decoder
        chars = sorted(list(set(vocab_text)))
        stoi = {ch: i for i, ch in enumerate(chars)}
        itos = {i: ch for i, ch in enumerate(chars)}
        
        def encode(text):
            return [stoi.get(c, 0) for c in text]
        
        def decode(indices):
            if isinstance(indices, torch.Tensor):
                indices = indices.tolist()
            return ''.join([itos.get(i, '') for i in indices])
        
    elif tokenizer_type == 'bpe':
        encoder = get_encoder()
        
        def encode(text):
            return encoder.encode(text)
        
        def decode(indices):
            if isinstance(indices, torch.Tensor):
                indices = indices.tolist()
            return encoder.decode(indices)
    else:
        raise ValueError(f"Unknown tokenizer type: {tokenizer_type}")
    
    # Encode prompt
    if prompt:
        idx = torch.tensor([encode(prompt)], dtype=torch.long, device=device)
    else:
        # Start with random token
        idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    
    # Generate
    print(f"Generating {max_new_tokens} tokens...")
    with torch.no_grad():
        generated = model.generate(
            idx,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
        )
    
    # Decode
    output = decode(generated[0])
    return output


def main():
    parser = argparse.ArgumentParser(description='Generate text with GPT')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to checkpoint')
    parser.add_argument('--prompt', type=str, default='', help='Input prompt')
    parser.add_argument('--max-new-tokens', type=int, default=100, help='Number of tokens to generate')
    parser.add_argument('--temperature', type=float, default=1.0, help='Sampling temperature')
    parser.add_argument('--top-k', type=int, default=None, help='Top-k sampling')
    parser.add_argument('--top-p', type=float, default=None, help='Top-p sampling')
    parser.add_argument('--device', type=str, default='auto', help='Device (cpu, cuda, auto)')
    parser.add_argument('--tokenizer', type=str, default='char', choices=['char', 'bpe'], help='Tokenizer type')
    parser.add_argument('--vocab-file', type=str, default=None, help='Vocabulary file for char tokenizer')
    
    args = parser.parse_args()
    
    # Load vocab text if provided
    vocab_text = None
    if args.vocab_file:
        with open(args.vocab_file, 'r', encoding='utf-8') as f:
            vocab_text = f.read()
    
    # Generate
    output = generate_text(
        checkpoint_path=args.checkpoint,
        prompt=args.prompt,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        device=args.device,
        tokenizer_type=args.tokenizer,
        vocab_text=vocab_text,
    )
    
    print("\n" + "="*50)
    print("Generated text:")
    print("="*50)
    print(output)
    print("="*50)


if __name__ == '__main__':
    main()
