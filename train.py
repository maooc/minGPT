#!/usr/bin/env python
"""
训练入口文件
与 `python main.py train` 行为一致
"""
import sys
import argparse

sys.path.insert(0, '.')


def main():
    parser = argparse.ArgumentParser(description="minGPT 训练入口")
    parser.add_argument('--config', type=str, default='configs/char_gpt.yaml', help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的 checkpoint 路径')
    parser.add_argument('--data', type=str, default=None, help='训练数据路径')
    
    # 将所有未知参数也传递下去
    args, unknown = parser.parse_known_args()
    
    from scripts.train import train
    train(args)


if __name__ == '__main__':
    main()
