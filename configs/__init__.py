"""
配置文件模块
"""
import os
import yaml

from utils.config import CfgNode


def get_default_config():
    """获取默认配置"""
    from models import GPT
    from trainer import Trainer
    from data import CharDataset

    C = CfgNode()

    # 系统配置
    C.system = CfgNode()
    C.system.seed = 3407
    C.system.work_dir = './outputs'
    C.system.device = 'auto'

    # 数据配置
    C.data = CharDataset.get_default_config()
    C.data.data_path = './data/input.txt'
    C.data.val_split = 0.1
    C.data.tokenizer_type = 'char'  # 'char' or 'bpe'

    # 模型配置
    C.model = GPT.get_default_config()

    # 训练器配置
    C.trainer = Trainer.get_default_config()

    # 生成配置
    C.generate = CfgNode()
    C.generate.max_new_tokens = 500
    C.generate.temperature = 1.0
    C.generate.do_sample = True
    C.generate.top_k = 10

    return C


def load_config(config_path):
    """从 YAML 文件加载配置"""
    config = get_default_config()
    if os.path.exists(config_path):
        config.merge_from_yaml(config_path)
    return config


def save_config(config, save_path):
    """保存配置到 YAML 文件"""
    config.save_to_yaml(save_path)
