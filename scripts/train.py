"""
训练脚本
"""
import os
import sys

# 将项目根目录添加到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from configs import load_config
from data.dataset import CharDataset, TextDataset
from models import GPT
from trainer import Trainer
from utils import set_seed, setup_logging, BPETokenizer


def create_dataset(config):
    """创建数据集"""
    # 读取数据
    with open(config.data.data_path, 'r', encoding='utf-8') as f:
        data = f.read()

    # 划分训练集和验证集
    if config.data.val_split > 0:
        n = len(data)
        train_data = data[:int(n * (1 - config.data.val_split))]
        val_data = data[int(n * (1 - config.data.val_split)):]
    else:
        train_data = data
        val_data = None

    # 创建数据集
    if config.data.tokenizer_type == 'char':
        train_dataset = CharDataset(config.data, train_data)
        val_dataset = CharDataset(config.data, val_data) if val_data else None
    elif config.data.tokenizer_type == 'bpe':
        tokenizer = BPETokenizer()
        train_dataset = TextDataset(config.data, train_data, tokenizer)
        val_dataset = TextDataset(config.data, val_data, tokenizer) if val_data else None
    else:
        raise ValueError(f"Unknown tokenizer type: {config.data.tokenizer_type}")

    return train_dataset, val_dataset


def train(args):
    """训练函数"""
    # 加载配置
    config = load_config(args.config)
    config.merge_from_args(sys.argv[1:])

    # 覆盖数据路径
    if args.data:
        config.data.data_path = args.data

    # 确保数据文件存在
    if not os.path.exists(config.data.data_path):
        print(f"数据文件不存在: {config.data.data_path}")
        print("请创建数据文件或使用 --data 参数指定数据路径")
        sys.exit(1)

    # 设置日志和随机种子
    setup_logging(config)
    set_seed(config.system.seed)

    # 创建数据集
    train_dataset, val_dataset = create_dataset(config)

    # 设置模型配置
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()

    # 创建模型
    model = GPT(config.model)

    # 创建训练器
    trainer = Trainer(config.trainer, model, train_dataset, val_dataset)

    # 加载 checkpoint（如果指定）
    if args.resume:
        trainer.load_checkpoint(args.resume)

    # 定义回调函数
    def batch_end_callback(trainer):
        if trainer.iter_num % 500 == 0:
            # 生成示例文本
            model.eval()
            tokenizer = train_dataset.get_tokenizer()
            with torch.no_grad():
                # 使用不同的提示进行生成
                if config.data.tokenizer_type == 'char':
                    context = "O God, O God!"
                    idx = torch.tensor([tokenizer.encode(context)], dtype=torch.long)[None, ...].to(trainer.device)
                else:
                    context = "Once upon a time"
                    idx = tokenizer(context).to(trainer.device)

                y = model.generate(
                    idx,
                    config.generate.max_new_tokens,
                    temperature=config.generate.temperature,
                    do_sample=config.generate.do_sample,
                    top_k=config.generate.top_k
                )[0]

                if config.data.tokenizer_type == 'char':
                    completion = ''.join([tokenizer.decode([int(i)]) for i in y])
                else:
                    completion = tokenizer.decode(y.cpu())

                print("\n" + "=" * 80)
                print(f"生成示例 (iter {trainer.iter_num}):")
                print(completion)
                print("=" * 80 + "\n")

            # 保存 checkpoint
            print("保存模型 checkpoint...")
            ckpt_path = os.path.join(config.system.work_dir, f"model_iter_{trainer.iter_num}.pt")
            trainer.save_checkpoint(ckpt_path, is_best=True)
            model.train()

    def new_best_callback(trainer):
        print(f"发现新的最佳模型! val_loss: {trainer.best_val_loss:.5f}")

    trainer.set_callback('on_batch_end', batch_end_callback)
    trainer.set_callback('on_new_best', new_best_callback)

    # 开始训练
    print("开始训练...")
    print(config)
    trainer.run()

    # 保存最终模型
    final_ckpt_path = os.path.join(config.system.work_dir, "model_final.pt")
    trainer.save_checkpoint(final_ckpt_path)
    print(f"训练完成! 最终模型已保存到: {final_ckpt_path}")


if __name__ == '__main__':
    class Args:
        config = 'configs/char_gpt.yaml'
        resume = None
        data = None

    train(Args())
