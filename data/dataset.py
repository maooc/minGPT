"""
数据集模块
"""
import torch
from torch.utils.data import Dataset

from utils.config import CfgNode
from utils.tokenizer import CharTokenizer


class CharDataset(Dataset):
    """
    字符级语言模型数据集，输出批次的字符序列
    """

    @staticmethod
    def get_default_config():
        C = CfgNode()
        C.block_size = 128
        return C

    def __init__(self, config, data):
        self.config = config

        chars = sorted(list(set(data)))
        data_size, vocab_size = len(data), len(chars)
        print('data has %d characters, %d unique.' % (data_size, vocab_size))

        self.tokenizer = CharTokenizer(chars)
        self.vocab_size = vocab_size
        self.data = data

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def get_tokenizer(self):
        return self.tokenizer

    def __len__(self):
        return len(self.data) - self.config.block_size

    def __getitem__(self, idx):
        # grab a chunk of (block_size + 1) characters from the data
        chunk = self.data[idx:idx + self.config.block_size + 1]
        # encode every character to an integer
        dix = self.tokenizer.encode(chunk)
        # return as tensors
        x = torch.tensor(dix[:-1], dtype=torch.long)
        y = torch.tensor(dix[1:], dtype=torch.long)
        return x, y


class TextDataset(Dataset):
    """
    通用文本数据集，使用 BPE 分词器
    """

    @staticmethod
    def get_default_config():
        C = CfgNode()
        C.block_size = 1024
        return C

    def __init__(self, config, data, tokenizer):
        self.config = config
        self.tokenizer = tokenizer

        # 编码整个数据集
        self.encoded_data = tokenizer.encode(data)
        print(f'data has {len(self.encoded_data)} tokens')

    def get_vocab_size(self):
        return self.tokenizer.vocab_size

    def get_block_size(self):
        return self.config.block_size

    def get_tokenizer(self):
        return self.tokenizer

    def __len__(self):
        return len(self.encoded_data) - self.config.block_size

    def __getitem__(self, idx):
        # grab a chunk of (block_size + 1) tokens from the data
        chunk = self.encoded_data[idx:idx + self.config.block_size + 1]
        # return as tensors
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def create_char_dataset(data_path, block_size=128):
    """
    从文件创建字符级数据集的辅助函数
    """
    config = CharDataset.get_default_config()
    config.block_size = block_size

    with open(data_path, 'r', encoding='utf-8') as f:
        data = f.read()

    return CharDataset(config, data)


def create_text_dataset(data_path, tokenizer, block_size=1024):
    """
    从文件创建通用文本数据集的辅助函数
    """
    config = TextDataset.get_default_config()
    config.block_size = block_size

    with open(data_path, 'r', encoding='utf-8') as f:
        data = f.read()

    return TextDataset(config, data, tokenizer)
