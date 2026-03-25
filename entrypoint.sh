#!/bin/bash
# minGPT Docker 入口脚本

echo "minGPT 容器启动中..."
echo "运行模式: $MODE"

case "$MODE" in
    "train")
        echo "启动训练模式..."
        python /app/training.py --data_path "$DATA_PATH"
        ;;
    "inference")
        echo "启动推理服务模式..."
        python /app/app.py
        ;;
    "demo")
        echo "运行 demo 脚本..."
        python -c "
from mingpt.model import GPT
from mingpt.trainer import Trainer
import torch

# 创建一个简单的 GPT 模型
model_config = GPT.get_default_config()
model_config.model_type = 'gpt-nano'
model_config.vocab_size = 50257
model_config.block_size = 128
model = GPT(model_config)

print('Demo: GPT 模型创建成功!')
print(f'模型参数数量: {sum(p.numel() for p in model.parameters())/1e6:.2f}M')
"
        ;;
    "generate")
        echo "运行文本生成..."
        python -c "
import os
import torch
from mingpt.model import GPT

# 创建一个小型 GPT 模型进行测试
model_config = GPT.get_default_config()
model_config.model_type = 'gpt-nano'
model_config.vocab_size = 256  # 使用简单的字符级词汇表
model_config.block_size = 64
model = GPT(model_config)
model.eval()

# 创建简单的输入 (使用随机输入测试生成能力)
print('创建测试模型成功，参数数量: %.2fM' % (sum(p.numel() for p in model.parameters())/1e6,))

# 使用简单的输入张量测试生成功能
x = torch.randint(0, 256, (1, 10))  # 随机输入
print('输入张量形状:', x.shape)

with torch.no_grad():
    y = model.generate(x, max_new_tokens=20, temperature=0.8, do_sample=True, top_k=10)

print('输出张量形状:', y.shape)
print('生成的 token 序列:', y[0].tolist())
print('✅ 文本生成功能测试通过!')
"
        ;;
    *)
        echo "未知模式: $MODE"
        echo "支持的模式: train, inference, demo, generate"
        exit 1
        ;;
esac
