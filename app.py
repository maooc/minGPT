import os
from typing import Optional

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from mingpt.model import GPT
from mingpt.utils import CfgNode as CN

app = FastAPI(
    title="minGPT Inference API",
    description="A simple REST API for text generation using minGPT",
    version="1.0.0",
)

model = None
device = None
model_config = None
stoi = None
itos = None


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 50
    temperature: float = 1.0
    do_sample: bool = True
    top_k: Optional[int] = 10


class GenerateResponse(BaseModel):
    generated_text: str
    prompt: str
    tokens_generated: int


class ModelInfo(BaseModel):
    model_type: str
    vocab_size: int
    block_size: int
    n_layer: int
    n_head: int
    n_embd: int
    device: str
    vocab_source: str


def create_demo_model():
    config = GPT.get_default_config()
    config.model_type = 'gpt-nano'
    config.vocab_size = 256
    config.block_size = 128
    model = GPT(config)
    demo_stoi = {chr(i): i for i in range(256)}
    demo_itos = {i: chr(i) for i in range(256)}
    return model, config, demo_stoi, demo_itos


def load_model_from_checkpoint(checkpoint_path: str):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    model_config_dict = checkpoint.get('model_config', checkpoint.get('config', {}))
    vocab_data = checkpoint.get('vocab', {})
    model_state_dict = checkpoint['model_state_dict']
    
    config = GPT.get_default_config()
    config.vocab_size = model_config_dict['vocab_size']
    config.block_size = model_config_dict['block_size']
    
    if model_config_dict.get('model_type'):
        config.model_type = model_config_dict['model_type']
    else:
        config.n_layer = model_config_dict['n_layer']
        config.n_head = model_config_dict['n_head']
        config.n_embd = model_config_dict['n_embd']
    
    model = GPT(config)
    model.load_state_dict(model_state_dict)
    
    stoi = vocab_data.get('stoi', {})
    itos = vocab_data.get('itos', {})
    
    if not stoi or not itos:
        raise ValueError("Checkpoint does not contain vocabulary (stoi/itos)")
    
    return model, config, stoi, itos


def encode_text(text: str, stoi: dict) -> torch.Tensor:
    tokens = []
    for char in text:
        if char in stoi:
            tokens.append(stoi[char])
        else:
            for fallback_char in [' ', '', None]:
                if fallback_char in stoi:
                    tokens.append(stoi[fallback_char])
                    break
            else:
                if tokens:
                    tokens.append(tokens[-1])
                else:
                    tokens.append(0)
    return torch.tensor([tokens], dtype=torch.long)


def decode_tokens(tokens: list, itos: dict) -> str:
    chars = []
    for token in tokens:
        if token in itos:
            chars.append(itos[token])
        else:
            chars.append('[UNK]')
    return ''.join(chars)


@app.on_event("startup")
async def startup_event():
    global model, device, model_config, stoi, itos
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    checkpoint_path = os.environ.get('MODEL_CHECKPOINT', None)
    vocab_source = "none"
    
    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            model, model_config, stoi, itos = load_model_from_checkpoint(checkpoint_path)
            vocab_source = "trained"
            print(f"Loaded model from checkpoint: {checkpoint_path}")
            print(f"  Vocab size: {model_config.vocab_size}")
            print(f"  Block size: {model_config.block_size}")
            print(f"  Model type: {model_config.model_type}")
        except Exception as e:
            print(f"Failed to load checkpoint: {e}")
            print("Falling back to demo model...")
            model, model_config, stoi, itos = create_demo_model()
            vocab_source = "demo"
    else:
        model, model_config, stoi, itos = create_demo_model()
        vocab_source = "demo"
        print("Created demo model (gpt-nano) for testing")
    
    model = model.to(device)
    model.eval()
    print(f"Model initialized successfully (vocab_source: {vocab_source})")


@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "model_loaded": model is not None,
        "vocab_loaded": stoi is not None and itos is not None
    }


@app.get("/")
async def root():
    return {
        "message": "minGPT Inference API",
        "endpoints": {
            "/generate": "POST - Generate text from prompt",
            "/model/info": "GET - Get model information",
            "/health": "GET - Health check",
            "/docs": "GET - API documentation",
        }
    }


@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    vocab_source = "trained" if stoi and len(stoi) > 256 else "demo"
    
    return ModelInfo(
        model_type=model_config.model_type if model_config.model_type else 'custom',
        vocab_size=model_config.vocab_size,
        block_size=model_config.block_size,
        n_layer=len(model.transformer.h),
        n_head=model_config.n_head if hasattr(model_config, 'n_head') else 0,
        n_embd=model_config.n_embd if hasattr(model_config, 'n_embd') else 0,
        device=device,
        vocab_source=vocab_source,
    )


@app.post("/generate", response_model=GenerateResponse)
async def generate_text(request: GenerateRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if stoi is None or itos is None:
        raise HTTPException(status_code=503, detail="Vocabulary not loaded")
    
    if len(request.prompt) == 0:
        raise HTTPException(status_code=400, detail="Prompt cannot be empty")
    
    if request.max_new_tokens <= 0:
        raise HTTPException(status_code=400, detail="max_new_tokens must be positive")
    
    try:
        idx = encode_text(request.prompt, stoi).to(device)
        
        with torch.no_grad():
            output_idx = model.generate(
                idx,
                max_new_tokens=request.max_new_tokens,
                temperature=request.temperature,
                do_sample=request.do_sample,
                top_k=request.top_k,
            )
        
        output_tokens = output_idx[0].tolist()
        generated_text = decode_tokens(output_tokens, itos)
        
        return GenerateResponse(
            generated_text=generated_text,
            prompt=request.prompt,
            tokens_generated=request.max_new_tokens,
        )
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/generate/tokens")
async def generate_tokens(prompt: str, max_new_tokens: int = 50):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    if stoi is None or itos is None:
        raise HTTPException(status_code=503, detail="Vocabulary not loaded")
    
    try:
        idx = encode_text(prompt, stoi).to(device)
        prompt_tokens = idx[0].tolist()
        
        with torch.no_grad():
            output_idx = model.generate(
                idx,
                max_new_tokens=max_new_tokens,
                temperature=1.0,
                do_sample=True,
                top_k=10,
            )
        
        output_tokens = output_idx[0].tolist()
        generated_text = decode_tokens(output_tokens, itos)
        
        return {
            "tokens": output_tokens,
            "prompt_tokens": prompt_tokens,
            "generated_tokens": output_tokens[len(prompt_tokens):],
            "generated_text": generated_text,
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
