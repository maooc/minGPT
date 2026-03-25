#!/bin/bash
set -e

# Docker entrypoint script for minGPT
# Supports different modes: train, inference, demo

MODE="${1:-${MODE:-inference}}"

echo "Starting minGPT in mode: $MODE"

case "$MODE" in
    train)
        echo "Running training script..."
        exec python training.py "${@:2}"
        ;;
    inference|api|serve)
        echo "Starting FastAPI inference server..."
        exec uvicorn app:app --host 0.0.0.0 --port 8000 "${@:2}"
        ;;
    demo)
        echo "Running demo..."
        exec python -c "
import torch
from mingpt.model import GPT
from mingpt.utils import set_seed

set_seed(3407)

# Create a simple demo model
config = GPT.get_default_config()
config.model_type = 'gpt-nano'
config.vocab_size = 100
config.block_size = 32
model = GPT(config)

print('Demo model created successfully!')
print(f'Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')

# Test forward pass
x = torch.randint(0, 100, (1, 10))
logits, loss = model(x)
print(f'Input shape: {x.shape}')
print(f'Output logits shape: {logits.shape}')
print('Demo completed successfully!')
"
        ;;
    shell|bash)
        echo "Starting shell..."
        exec /bin/bash "${@:2}"
        ;;
    *)
        echo "Unknown mode: $MODE"
        echo "Available modes: train, inference, demo, shell"
        exit 1
        ;;
esac
