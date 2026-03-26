"""
主入口文件
"""
import sys
import argparse


def main():
    parser = argparse.ArgumentParser(description="minGPT: 一个 minimal 的 GPT 实现")
    subparsers = parser.add_subparsers(dest='command', help='可用命令')

    # 训练命令
    train_parser = subparsers.add_parser('train', help='训练模型')
    train_parser.add_argument('--config', type=str, default='configs/char_gpt.yaml', help='配置文件路径')
    train_parser.add_argument('--resume', type=str, default=None, help='恢复训练的 checkpoint 路径')
    train_parser.add_argument('--data', type=str, default=None, help='训练数据路径')

    # 生成命令
    generate_parser = subparsers.add_parser('generate', help='生成文本')
    generate_parser.add_argument('--config', type=str, default='configs/char_gpt.yaml', help='配置文件路径')
    generate_parser.add_argument('--checkpoint', type=str, required=True, help='模型 checkpoint 路径')
    generate_parser.add_argument('--prompt', type=str, default='Hello', help='生成提示文本')
    generate_parser.add_argument('--max_tokens', type=int, default=500, help='最大生成 token 数')
    generate_parser.add_argument('--temperature', type=float, default=1.0, help='采样温度')
    generate_parser.add_argument('--top_k', type=int, default=10, help='Top-k 采样')

    args = parser.parse_args()

    if args.command == 'train':
        from scripts.train import train
        train(args)
    elif args.command == 'generate':
        from scripts.generate import generate
        generate(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
