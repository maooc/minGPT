"""
文本生成脚本
"""
import os
import sys

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from configs import load_config
from models import GPT
from trainer import Generator
from utils import set_seed, BPETokenizer, CharTokenizer


def load_tokenizer(config, checkpoint):
    """加载分词器"""
    if config.data.tokenizer_type == 'bpe':
        return BPETokenizer()
    elif config.data.tokenizer_type == 'char':
        # 字符级分词器需要从 checkpoint 中获取字符表
        if 'tokenizer' in checkpoint:
            tokenizer_data = checkpoint['tokenizer']
            return CharTokenizer(tokenizer_data['chars'])
        else:
            # 如果 checkpoint 中没有保存分词器信息，需要从数据文件加载
            with open(config.data.data_path, 'r', encoding='utf-8') as f:
                data = f.read()
            return CharTokenizer(data)
    else:
        raise ValueError(f"Unknown tokenizer type: {config.data.tokenizer_type}")


def generate(args):
    """生成函数"""
    # 加载配置
    config = load_config(args.config)

    # 设置随机种子
    set_seed(config.system.seed)

    # 加载 checkpoint
    checkpoint = torch.load(args.checkpoint, map_location='cpu')

    # 加载分词器
    tokenizer = load_tokenizer(config, checkpoint)

    # 创建生成器
    generator = Generator.from_checkpoint(
        checkpoint_path=args.checkpoint,
        model_cls=GPT,
        tokenizer=tokenizer,
        device=config.system.device
    )

    # 生成文本
    print(f"\n提示文本: {args.prompt}")
    print("生成中...\n")

    generated_text = generator.generate_text(
        prompt=args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        do_sample=True,
        top_k=args.top_k
    )

    print("=" * 80)
    print(generated_text)
    print("=" * 80 + "\n")

    return generated_text


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description="GPT 文本生成")
    parser.add_argument('--config', type=str, default='configs/char_gpt.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--prompt', type=str, default='Hello', help='生成提示文本')
    parser.add_argument('--max_tokens', type=int, default=500, help='最大生成 token 数')
    parser.add_argument('--temperature', type=float, default=1.0, help='采样温度')
    parser.add_argument('--top_k', type=int, default=10, help='Top-k 采样')

    args = parser.parse_args()
    generate(args)
