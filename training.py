"""
minGPT 统一训练入口脚本
支持字符级语言模型训练，可通过参数指定 dataset 路径
"""

import os
import sys
import argparse
import torch
from torch.utils.data import Dataset

from mingpt.model import GPT
from mingpt.trainer import Trainer
from mingpt.utils import set_seed, setup_logging, CfgNode as CN

# -----------------------------------------------------------------------------

def get_config():
    """获取默认配置"""
    C = CN()

    # 系统配置
    C.system = CN()
    C.system.seed = 3407
    C.system.work_dir = './out/chargpt'

    # 数据配置
    C.data = CharDataset.get_default_config()

    # 模型配置
    C.model = GPT.get_default_config()
    C.model.model_type = 'gpt-mini'

    # 训练配置
    C.trainer = Trainer.get_default_config()
    C.trainer.learning_rate = 5e-4  # 小模型可以用稍大的学习率
    C.trainer.max_iters = 2000  # 默认训练迭代次数

    return C

# -----------------------------------------------------------------------------

class CharDataset(Dataset):
    """
    字符级数据集，输出字符批次
    """

    @staticmethod
    def get_default_config():
        C = CN()
        C.block_size = 128
        return C

    def __init__(self, config, data):
        self.config = config

        chars = sorted(list(set(data)))
        data_size, vocab_size = len(data), len(chars)
        print('数据包含 %d 个字符，%d 个唯一字符。' % (data_size, vocab_size))

        self.stoi = { ch:i for i,ch in enumerate(chars) }
        self.itos = { i:ch for i,ch in enumerate(chars) }
        self.vocab_size = vocab_size
        self.data = data

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def __len__(self):
        return len(self.data) - self.config.block_size

    def __getitem__(self, idx):
        # 获取一块 (block_size + 1) 个字符
        chunk = self.data[idx:idx + self.config.block_size + 1]
        # 将每个字符编码为整数
        dix = [self.stoi[s] for s in chunk]
        # 返回张量
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y

# -----------------------------------------------------------------------------

def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='minGPT 训练脚本')
    parser.add_argument('--data_path', type=str, default='input.txt', help='训练数据文件路径')
    parser.add_argument('--model_type', type=str, default='gpt-mini', help='模型类型 (gpt-nano, gpt-micro, gpt-mini, gpt2 等)')
    parser.add_argument('--batch_size', type=int, default=64, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=5e-4, help='学习率')
    parser.add_argument('--max_iters', type=int, default=2000, help='最大训练迭代次数')
    parser.add_argument('--block_size', type=int, default=128, help='序列块大小')
    parser.add_argument('--work_dir', type=str, default='./out/chargpt', help='输出目录')
    args = parser.parse_args()

    # 获取默认配置并从命令行覆盖
    config = get_config()
    
    # 更新配置
    config.system.work_dir = args.work_dir
    config.model.model_type = args.model_type
    config.trainer.batch_size = args.batch_size
    config.trainer.learning_rate = args.learning_rate
    config.trainer.max_iters = args.max_iters
    config.data.block_size = args.block_size

    # 合并命令行其他参数（过滤掉已由 argparse 解析的长格式参数）
    config_args = []
    for arg in sys.argv[1:]:
        # 只处理未被 argparse 解析的、符合 mingpt 格式的参数（如 --model.n_layer=10）
        if arg.startswith('--') and '=' in arg and '.' in arg.split('=')[0]:
            config_args.append(arg)
    config.merge_from_args(config_args)
    
    print("="*50)
    print("配置信息:")
    print(config)
    print("="*50)
    
    # 设置日志和随机种子
    setup_logging(config)
    set_seed(config.system.seed)

    # 构建训练数据集
    if not os.path.exists(args.data_path):
        print(f"错误: 数据文件 {args.data_path} 不存在!")
        print("请提供正确的训练数据文件路径")
        sys.exit(1)
    
    text = open(args.data_path, 'r', encoding='utf-8').read()
    train_dataset = CharDataset(config.data, text)

    # 构建模型
    config.model.vocab_size = train_dataset.get_vocab_size()
    config.model.block_size = train_dataset.get_block_size()
    model = GPT(config.model)

    # 构建训练器
    trainer = Trainer(config.trainer, model, train_dataset)

    # 迭代回调函数
    def batch_end_callback(trainer):

        if trainer.iter_num % 10 == 0:
            print(f"iter_dt {trainer.iter_dt * 1000:.2f}ms; iter {trainer.iter_num}: train loss {trainer.loss.item():.5f}")

        if trainer.iter_num % 500 == 0:
            # 评估模型并生成样本
            model.eval()
            with torch.no_grad():
                # 从模型中采样...
                # 使用数据集中存在的字符作为初始上下文
                context = list(train_dataset.stoi.keys())[0] * 10  # 使用词汇表中的第一个字符
                x = torch.tensor([train_dataset.stoi[s] for s in context], dtype=torch.long)[None,...].to(trainer.device)
                y = model.generate(x, 500, temperature=1.0, do_sample=True, top_k=10)[0]
                completion = ''.join([train_dataset.itos[int(i)] for i in y])
                print("-"*50)
                print("生成样本:")
                print(completion)
                print("-"*50)
            
            # 保存最新模型
            print("保存模型...")
            ckpt_path = os.path.join(config.system.work_dir, "model.pt")
            torch.save(model.state_dict(), ckpt_path)
            
            # 保存词汇表
            vocab_path = os.path.join(config.system.work_dir, "vocab.pt")
            torch.save({
                'stoi': train_dataset.stoi,
                'itos': train_dataset.itos,
                'vocab_size': train_dataset.vocab_size,
                'block_size': train_dataset.get_block_size()
            }, vocab_path)
            
            # 恢复模型到训练模式
            model.train()

    trainer.set_callback('on_batch_end', batch_end_callback)

    # 开始训练
    print("开始训练...")
    trainer.run()
    
    # 训练完成后保存最终模型
    print("训练完成，保存最终模型...")
    final_ckpt_path = os.path.join(config.system.work_dir, "model_final.pt")
    torch.save(model.state_dict(), final_ckpt_path)
    print(f"最终模型已保存到: {final_ckpt_path}")

if __name__ == '__main__':
    main()
