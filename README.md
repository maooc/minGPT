# minGPT

A minimal, clean, and modular PyTorch implementation of GPT (Generative Pre-trained Transformer).

## Features

- **Modular Architecture**: Clean separation of concerns with dedicated modules for data, models, training, and utilities
- **PyTorch 2.x Support**: Compatible with PyTorch 2.x, with optional `torch.compile` support for faster training
- **Flexible Configuration**: YAML-based configuration system for easy experimentation
- **Checkpointing**: Save and resume training from checkpoints
- **Text Generation**: Simple API for generating text from trained models
- **Comprehensive Testing**: Unit tests for all major components

## Project Structure

```
mingpt/
├── data/               # Data loading and tokenization
│   ├── __init__.py
│   ├── dataset.py      # Dataset classes (CharDataset, TextDataset, BPEDataset)
│   └── tokenizer.py    # Tokenizer classes (CharTokenizer, BPETokenizer)
├── models/             # GPT model architecture
│   ├── __init__.py
│   ├── gpt.py          # GPT model implementation
│   └── config.py       # Model configurations
├── trainer/            # Training loop and optimization
│   ├── __init__.py
│   ├── trainer.py      # Trainer class
│   └── config.py       # Training configuration
├── utils/              # Utilities
│   ├── __init__.py
│   ├── bpe.py          # BPE tokenizer
│   ├── sampling.py     # Sampling utilities (top-k, top-p)
│   └── helpers.py      # Helper functions
├── configs/            # Configuration files
│   ├── __init__.py
│   ├── loader.py       # Config loading utilities
│   └── default.yaml    # Default configuration
├── scripts/            # Training and generation scripts
│   ├── __init__.py
│   ├── train.py        # Training script
│   └── generate.py     # Generation script
└── tests/              # Unit tests
    ├── __init__.py
    ├── test_model.py   # Model tests
    ├── test_data.py    # Data tests
    └── test_training.py # Training tests

# Entry points
main.py                 # Unified CLI entry point
train.py                # Training entry point
generate.py             # Generation entry point
```

## Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/minGPT.git
cd minGPT

# Install dependencies
pip install torch pyyaml regex requests

# Optional: Install transformers for pretrained models
pip install transformers
```

## Quick Start

### Training a Model

Train a small GPT model on the default Shakespeare dataset:

```bash
# Using the main entry point
python main.py train --model-type gpt-nano --max-iters 1000

# Or using the train script directly
python train.py --model-type gpt-nano --batch-size 64 --max-iters 1000

# With custom data
python main.py train --train-file data/my_text.txt --model-type gpt-micro
```

Available model types:
- `gpt-nano`: 3 layers, 3 heads, 48 embedding dim (~0.1M params)
- `gpt-micro`: 4 layers, 4 heads, 128 embedding dim (~0.5M params)
- `gpt-mini`: 6 layers, 6 heads, 192 embedding dim (~1.5M params)
- `gpt2`: 12 layers, 12 heads, 768 embedding dim (~124M params)
- `gpt2-medium`, `gpt2-large`, `gpt2-xl`: Larger variants

### Generating Text

Generate text from a trained model:

```bash
# Using the main entry point
python main.py generate --checkpoint checkpoints/best_model.pt --prompt "Hello world" --max-new-tokens 100

# Or using the generate script directly
python generate.py --checkpoint checkpoints/best_model.pt --prompt "Once upon a time" --temperature 0.8
```

### Running Tests

```bash
# Run all tests
python main.py test

# Run with verbose output
python main.py test --verbose

# Or using pytest
python -m pytest mingpt/tests/
```

## Configuration

You can customize training and model parameters using YAML configuration files:

```yaml
# my_config.yaml
model:
  model_type: "gpt-nano"
  block_size: 128
  vocab_size: null  # Auto-detected from data

training:
  batch_size: 64
  learning_rate: 0.001
  max_iters: 10000
  device: "auto"
  use_compile: true  # Enable torch.compile (PyTorch 2.x)

data:
  tokenizer_type: "char"
  train_file: "data/train.txt"
  val_split: 0.1
```

Then use it:

```bash
python main.py train --config my_config.yaml
```

## Python API

### Training

```python
from mingpt.models import GPT, GPTConfig, get_model_config
from mingpt.trainer import Trainer, TrainConfig
from mingpt.data import CharDataset

# Load data
with open('input.txt', 'r') as f:
    text = f.read()

train_dataset = CharDataset(text, block_size=128)

# Create model
model_config = get_model_config('gpt-nano', vocab_size=train_dataset.vocab_size, block_size=128)
model = GPT(model_config)

# Configure training
train_config = TrainConfig(
    batch_size=64,
    learning_rate=0.001,
    max_iters=10000,
    device='cuda',
)

# Train
trainer = Trainer(train_config, model, train_dataset)
trainer.train()
```

### Generation

```python
from mingpt.scripts.generate import generate_text

output = generate_text(
    checkpoint_path='checkpoints/best_model.pt',
    prompt='Once upon a time',
    max_new_tokens=100,
    temperature=0.8,
    top_k=40,
)
print(output)
```

### Using Pretrained GPT-2

```python
from mingpt.models import GPT

# Load pretrained GPT-2
model = GPT.from_pretrained('gpt2')  # or 'gpt2-medium', 'gpt2-large', 'gpt2-xl'

# Generate
import torch
idx = torch.zeros((1, 1), dtype=torch.long)
generated = model.generate(idx, max_new_tokens=100, do_sample=True)
```

## PyTorch 2.x Optimization

To enable `torch.compile` for faster training:

```bash
python main.py train --model-type gpt-nano --use-compile
```

Or in configuration:

```yaml
training:
  use_compile: true
  compile_mode: "default"  # or "reduce-overhead", "max-autotune"
```

## Development

### Running Tests

```bash
# Run all tests
python -m unittest discover mingpt/tests/

# Run specific test file
python -m unittest mingpt.tests.test_model

# Run with coverage
pip install coverage
coverage run -m unittest discover mingpt/tests/
coverage report
```

### Project Structure Guidelines

- **data/**: All data-related code (datasets, tokenizers)
- **models/**: Model architecture and configurations
- **trainer/**: Training loop, optimization, checkpointing
- **utils/**: Helper functions and utilities
- **configs/**: Configuration loading and default configs
- **scripts/**: High-level training and generation scripts
- **tests/**: Unit tests mirroring the source structure

## License

MIT License

## Acknowledgments

This implementation is based on [karpathy/minGPT](https://github.com/karpathy/minGPT) and follows the architecture described in the GPT-2 paper.
