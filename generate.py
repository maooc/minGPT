#!/usr/bin/env python
"""
文本生成入口文件
与 `python main.py generate` 行为一致
"""
import sys
import argparse

sys.path.insert(0, '.')


def main():
    parser = argparse.ArgumentParser(description="minGPT 文本生成入口")
    parser.add_argument('--config', type=str, default='configs/char_gpt.yaml', help='配置文件路径')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    parser.add_argument('--prompt', type=str, default='Hello', help='生成提示文本')
    parser.add_argument('--max_tokens', type=int, default=500, help='最大生成 token 数')
    parser.add_argument('--temperature', type=float, default=1.0, help='采样温度')
    parser.add_argument('--top_k', type=int, default=10, help='Top-k 采样')
    
    args = parser.parse_args()
    
    from scripts.generate import generate
    generate(args)


if __name__ == '__main__':
    main()
