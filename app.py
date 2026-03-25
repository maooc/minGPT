"""
FastAPI 推理服务 - minGPT
提供 POST /generate 接口用于文本生成
"""

import os
import torch
import argparse
from typing import Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from mingpt.model import GPT
from mingpt.bpe import BPETokenizer

app = FastAPI(
    title="minGPT Inference API",
    description="基于 minGPT 的文本生成推理服务",
    version="1.0.0"
)

# 全局变量存储模型和分词器
model = None
tokenizer = None
device = 'cuda' if torch.cuda.is_available() else 'cpu'

class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: Optional[int] = 100
    temperature: Optional[float] = 1.0
    top_k: Optional[int] = None
    do_sample: Optional[bool] = True

class GenerateResponse(BaseModel):
    prompt: str
    completion: str
    model: str
    device: str

def load_model(model_type: str = 'gpt2', model_path: str = None, vocab_size: int = 50257, block_size: int = 1024):
    """加载 GPT 模型
    支持两种模式:
    1. 从 HuggingFace 加载预训练模型 (仅限 gpt2, gpt2-medium, gpt2-large, gpt2-xl)
    2. 从头创建一个新模型 (适用于 gpt-nano, gpt-micro, gpt-mini 等)
    """
    global model, tokenizer
    print(f"加载模型: {model_type} 到设备: {device}")
    
    # 预训练模型类型
    pretrained_types = {'gpt2', 'gpt2-medium', 'gpt2-large', 'gpt2-xl'}
    
    if model_type in pretrained_types:
        # 从 HuggingFace 加载预训练模型
        model = GPT.from_pretrained(model_type)
        # 加载 BPE 分词器 (仅用于预训练模型)
        tokenizer = BPETokenizer()
    else:
        # 从头创建新模型 (用于测试和自定义训练)
        model_config = GPT.get_default_config()
        model_config.model_type = model_type
        model_config.vocab_size = vocab_size
        model_config.block_size = block_size
        model = GPT(model_config)
        
        # 对于自定义模型，使用简单的字符级分词器占位符
        # 注意: 在实际生产环境中需要使用训练好的分词器
        tokenizer = None
        print(f"注意: {model_type} 是自定义模型类型，未使用预训练权重")
    
    model.to(device)
    model.eval()
    print("模型加载完成!")
    return model, tokenizer

@app.on_event("startup")
async def startup_event():
    """应用启动时加载模型"""
    model_type = os.getenv('MODEL_TYPE', 'gpt2')
    load_model(model_type)

@app.get("/")
async def root():
    return {
        "message": "minGPT Inference API",
        "version": "1.0.0",
        "device": device,
        "endpoints": {
            "/generate": "POST - 文本生成接口",
            "/health": "GET - 健康检查接口"
        }
    }

@app.get("/health")
async def health_check():
    """健康检查接口"""
    return {
        "status": "healthy",
        "device": device,
        "model_loaded": model is not None
    }

@app.post("/generate", response_model=GenerateResponse)
async def generate(request: GenerateRequest):
    """
    文本生成接口
    - prompt: 输入文本提示
    - max_new_tokens: 生成的最大 token 数量
    - temperature: 采样温度 (越高越随机)
    - top_k: 仅保留概率最高的 k 个 token
    - do_sample: 是否采样 (False 表示贪心搜索)
    """
    global model, tokenizer
    
    if model is None:
        raise HTTPException(status_code=500, detail="模型未加载")
    
    try:
        if tokenizer is not None:
            # 使用 BPE 分词器 (预训练模型)
            x = tokenizer(request.prompt).to(device)
            
            # 生成文本
            with torch.no_grad():
                y = model.generate(
                    x,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    do_sample=request.do_sample,
                    top_k=request.top_k
                )
            
            # 解码输出
            completion = tokenizer.decode(y[0])
        else:
            # 无分词器模式 (测试用) - 简单的字符级编码
            # 注意: 这仅用于测试，实际使用需要训练好的分词器
            chars = sorted(list(set(request.prompt + 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.!?;:\'\"-()')))
            stoi = {ch: i for i, ch in enumerate(chars)}
            itos = {i: ch for i, ch in enumerate(chars)}
            
            # 编码
            x = torch.tensor([stoi.get(ch, 0) for ch in request.prompt], dtype=torch.long)[None, ...].to(device)
            
            # 生成
            with torch.no_grad():
                y = model.generate(
                    x,
                    max_new_tokens=request.max_new_tokens,
                    temperature=request.temperature,
                    do_sample=request.do_sample,
                    top_k=request.top_k
                )
            
            # 解码
            completion = ''.join([itos.get(int(i), '?') for i in y[0]])
        
        return GenerateResponse(
            prompt=request.prompt,
            completion=completion,
            model=os.getenv('MODEL_TYPE', 'gpt-nano'),
            device=device
        )
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"生成失败: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    
    parser = argparse.ArgumentParser(description="minGPT 推理服务")
    parser.add_argument("--host", default="0.0.0.0", help="服务主机地址")
    parser.add_argument("--port", type=int, default=8000, help="服务端口")
    parser.add_argument("--model_type", default="gpt2", help="模型类型")
    args = parser.parse_args()
    
    # 设置环境变量
    os.environ['MODEL_TYPE'] = args.model_type
    
    # 加载模型
    load_model(args.model_type)
    
    # 启动服务
    uvicorn.run(
        "app:app",
        host=args.host,
        port=args.port,
        reload=False
    )
