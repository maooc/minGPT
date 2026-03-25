"""
FastAPI inference service for minGPT
Provides REST API endpoints for text generation
"""

import os
import json
import torch
from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager

from mingpt.model import GPT
from mingpt.bpe import BPETokenizer
from mingpt.utils import set_seed

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
model_config = None


class CharTokenizer:
    """Character-level tokenizer for loading trained models"""
    
    def __init__(self, vocab: Dict[str, Any]):
        self.vocab = vocab
        self.stoi = vocab['stoi']
        self.itos = {int(k): v for k, v in vocab['itos'].items()}
        self.vocab_size = vocab['vocab_size']
    
    def __call__(self, text: str) -> torch.Tensor:
        """Encode text to tensor"""
        indices = [self.stoi.get(c, 0) for c in text]
        return torch.tensor([indices], dtype=torch.long)
    
    def encode(self, text: str) -> torch.Tensor:
        """Encode text to tensor"""
        indices = [self.stoi.get(c, 0) for c in text]
        return torch.tensor(indices, dtype=torch.long)
    
    def decode(self, indices: torch.Tensor) -> str:
        """Decode tensor to text"""
        if indices.dim() == 2:
            indices = indices[0]
        return ''.join([self.itos.get(int(i), '?') for i in indices])


class GenerateRequest(BaseModel):
    """Request model for text generation"""
    prompt: str = Field(..., description="Input text prompt", min_length=1)
    max_new_tokens: int = Field(default=100, ge=1, le=2048, description="Number of tokens to generate")
    temperature: float = Field(default=1.0, ge=0.1, le=2.0, description="Sampling temperature")
    do_sample: bool = Field(default=True, description="Whether to use sampling")
    top_k: Optional[int] = Field(default=None, ge=1, description="Top-k sampling parameter")
    seed: Optional[int] = Field(default=None, description="Random seed for reproducibility")


class GenerateResponse(BaseModel):
    """Response model for text generation"""
    generated_text: str = Field(..., description="Generated text")
    prompt: str = Field(..., description="Original prompt")
    tokens_generated: int = Field(..., description="Number of tokens generated")
    model_type: str = Field(..., description="Model type used")


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    model_loaded: bool
    model_type: Optional[str] = None
    device: Optional[str] = None
    vocab_type: Optional[str] = None


def load_model():
    """Load the GPT model and tokenizer"""
    global model, tokenizer, device, model_config

    # Determine device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Get model configuration from environment or use defaults
    model_type = os.getenv('MODEL_TYPE', 'gpt2')
    model_path = os.getenv('MODEL_PATH', None)

    # Initialize model
    if model_path and os.path.exists(model_path):
        # Load custom trained model
        print(f"Loading custom model from {model_path}")
        checkpoint = torch.load(model_path, map_location=device)
        
        # Check if this is a full checkpoint or just state dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            print("Loading from full checkpoint format")
            state_dict = checkpoint['model_state_dict']
            
            # Get model configuration from checkpoint
            if 'model_config' in checkpoint:
                saved_config = checkpoint['model_config']
                print(f"Checkpoint model config: {saved_config}")
                
                config = GPT.get_default_config()
                config.model_type = saved_config.get('model_type', model_type)
                config.vocab_size = saved_config.get('vocab_size', 50257)
                config.block_size = saved_config.get('block_size', 1024)
                
                # Override with explicit n_layer, n_head, n_embd if available
                if 'n_layer' in saved_config and saved_config['n_layer']:
                    config.n_layer = saved_config['n_layer']
                if 'n_head' in saved_config and saved_config['n_head']:
                    config.n_head = saved_config['n_head']
                if 'n_embd' in saved_config and saved_config['n_embd']:
                    config.n_embd = saved_config['n_embd']
                    
            elif 'config' in checkpoint and 'model' in checkpoint['config']:
                # Fallback to old format
                saved_model_config = checkpoint['config']['model']
                config = GPT.get_default_config()
                config.model_type = saved_model_config.get('model_type', model_type)
                config.vocab_size = saved_model_config.get('vocab_size', 50257)
                config.block_size = saved_model_config.get('block_size', 1024)
            else:
                config = GPT.get_default_config()
                config.model_type = model_type
                config.vocab_size = 50257
                config.block_size = 1024
            
            model = GPT(config)
            model.load_state_dict(state_dict)
            
            # Setup tokenizer based on vocab type
            if 'vocab' in checkpoint:
                vocab = checkpoint['vocab']
                vocab_type = vocab.get('type', 'bpe')
                print(f"Vocabulary type: {vocab_type}")
                
                if vocab_type == 'char':
                    tokenizer = CharTokenizer(vocab)
                    print(f"Loaded character-level tokenizer with vocab size {vocab['vocab_size']}")
                else:
                    tokenizer = BPETokenizer()
                    print("Loaded BPE tokenizer")
            else:
                # Try to load vocab from separate file
                vocab_path = os.path.join(os.path.dirname(model_path), 'vocab.json')
                if os.path.exists(vocab_path):
                    with open(vocab_path, 'r', encoding='utf-8') as f:
                        vocab = json.load(f)
                    vocab_type = vocab.get('type', 'bpe')
                    if vocab_type == 'char':
                        tokenizer = CharTokenizer(vocab)
                        print(f"Loaded character-level tokenizer from {vocab_path}")
                    else:
                        tokenizer = BPETokenizer()
                else:
                    tokenizer = BPETokenizer()
                    print("No vocabulary found, using BPE tokenizer")
        else:
            # Just a state dict
            print("Loading from state dict only")
            config = GPT.get_default_config()
            config.model_type = model_type
            config.vocab_size = 50257
            config.block_size = 1024
            model = GPT(config)
            model.load_state_dict(checkpoint)
            tokenizer = BPETokenizer()
    else:
        # Load pretrained model
        print(f"Loading pretrained model: {model_type}")
        try:
            model = GPT.from_pretrained(model_type)
            tokenizer = BPETokenizer()
        except Exception as e:
            print(f"Failed to load pretrained model: {e}")
            print("Falling back to creating a small model for testing...")
            config = GPT.get_default_config()
            config.model_type = 'gpt-nano'
            config.vocab_size = 50257
            config.block_size = 128
            model = GPT(config)
            tokenizer = BPETokenizer()

    model.to(device)
    model.eval()
    
    # Store model config for health check
    model_config = {
        'model_type': model_type,
        'vocab_size': model.transformer.wte.num_embeddings,
        'block_size': model.block_size,
    }
    
    print("Model loaded successfully!")
    print(f"Model config: {model_config}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup and shutdown"""
    # Startup
    print("Loading model...")
    load_model()
    yield
    # Shutdown
    print("Shutting down...")


app = FastAPI(
    title="minGPT Inference API",
    description="REST API for GPT text generation using minGPT",
    version="1.0.0",
    lifespan=lifespan
)


@app.get("/", response_model=dict)
async def root():
    """Root endpoint with API information"""
    return {
        "name": "minGPT Inference API",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/health",
        "generate_url": "/generate"
    }


@app.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    vocab_type = None
    if hasattr(tokenizer, 'vocab'):
        vocab_type = tokenizer.vocab.get('type', 'unknown')
    elif isinstance(tokenizer, BPETokenizer):
        vocab_type = 'bpe'
    
    return HealthResponse(
        status="healthy" if model is not None else "unhealthy",
        model_loaded=model is not None,
        model_type=os.getenv('MODEL_TYPE', 'gpt2') if model is not None else None,
        device=device if model is not None else None,
        vocab_type=vocab_type
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """
    Generate text based on the provided prompt

    - **prompt**: Input text to continue
    - **max_new_tokens**: Number of new tokens to generate (1-2048)
    - **temperature**: Sampling temperature (0.1-2.0)
    - **do_sample**: Whether to use sampling (True) or greedy decoding (False)
    - **top_k**: Optional top-k sampling parameter
    - **seed**: Optional random seed for reproducibility
    """
    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    try:
        # Set seed if provided
        if request.seed is not None:
            set_seed(request.seed)

        # Tokenize input
        if request.prompt.strip() == '':
            # Unconditional generation
            if isinstance(tokenizer, CharTokenizer):
                # For char tokenizer, use a default starting character
                x = torch.tensor([[0]], dtype=torch.long).to(device)
            else:
                x = torch.tensor([[tokenizer.encoder.encoder['<|endoftext|>']]], dtype=torch.long).to(device)
        else:
            if isinstance(tokenizer, CharTokenizer):
                x = tokenizer(request.prompt).to(device)
            else:
                x = tokenizer(request.prompt).to(device)

        # Ensure batch dimension
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # Generate
        with torch.no_grad():
            y = model.generate(
                x,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                do_sample=request.do_sample,
                top_k=request.top_k
            )

        # Decode output
        if isinstance(tokenizer, CharTokenizer):
            generated_text = tokenizer.decode(y[0].cpu())
        else:
            generated_text = tokenizer.decode(y[0].cpu().squeeze())

        # Calculate tokens generated
        tokens_generated = y.shape[1] - x.shape[1]

        return GenerateResponse(
            generated_text=generated_text,
            prompt=request.prompt,
            tokens_generated=tokens_generated,
            model_type=os.getenv('MODEL_TYPE', 'gpt2')
        )

    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/generate/simple")
async def generate_simple(prompt: str, max_tokens: int = 100):
    """
    Simple generation endpoint with query parameters

    - **prompt**: Input text to continue
    - **max_tokens**: Maximum number of tokens to generate
    """
    request = GenerateRequest(prompt=prompt, max_new_tokens=max_tokens)
    return await generate(request)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
