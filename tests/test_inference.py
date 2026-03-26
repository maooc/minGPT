"""
推理测试
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from models import GPT
from trainer import Generator
from utils.tokenizer import CharTokenizer, BPETokenizer


class TestInference:
    """推理测试类"""

    @pytest.fixture
    def char_tokenizer(self):
        """字符级分词器（包含足够多的字符以匹配100个词汇表大小）"""
        # 创建足够多的字符
        base_chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,;!?:'\"()[]{}"
        extra_chars = ''.join(chr(i) for i in range(256, 300))  # 添加额外字符
        all_chars = list(base_chars + extra_chars)
        return CharTokenizer(all_chars)

    @pytest.fixture
    def small_model_config(self, char_tokenizer):
        """小模型配置"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = char_tokenizer.vocab_size
        config.block_size = 32
        return config

    @pytest.fixture
    def small_model(self, small_model_config):
        """小模型实例"""
        return GPT(small_model_config)

    def test_generator_creation(self, small_model, char_tokenizer):
        """测试生成器创建"""
        generator = Generator(small_model, char_tokenizer)
        assert generator is not None
        assert generator.model is not None
        assert generator.tokenizer is not None

    def test_generate_text_basic(self, small_model, char_tokenizer):
        """测试基本文本生成"""
        generator = Generator(small_model, char_tokenizer)
        prompt = "Hello"

        generated = generator.generate_text(
            prompt=prompt,
            max_new_tokens=20,
            temperature=1.0,
            do_sample=True
        )

        assert generated is not None
        assert isinstance(generated, str)
        assert len(generated) > len(prompt)

    def test_generate_text_deterministic(self, small_model, char_tokenizer):
        """测试确定性生成"""
        generator = Generator(small_model, char_tokenizer)
        prompt = "Test"

        generated1 = generator.generate_text(
            prompt=prompt,
            max_new_tokens=10,
            temperature=0.0,
            do_sample=False
        )

        generated2 = generator.generate_text(
            prompt=prompt,
            max_new_tokens=10,
            temperature=0.0,
            do_sample=False
        )

        # 不采样时应该相同
        assert generated1 == generated2

    def test_generate_with_top_k(self, small_model, char_tokenizer):
        """测试 Top-k 采样"""
        generator = Generator(small_model, char_tokenizer)
        prompt = "Top k test"

        generated = generator.generate_text(
            prompt=prompt,
            max_new_tokens=15,
            temperature=0.7,
            do_sample=True,
            top_k=5
        )

        assert generated is not None
        assert isinstance(generated, str)

    def test_device_placement(self, small_model, char_tokenizer):
        """测试设备放置"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        generator = Generator(small_model, char_tokenizer, device=device)

        assert generator.device == device
        assert next(generator.model.parameters()).device.type == device

    def test_model_in_eval_mode(self, small_model, char_tokenizer):
        """测试生成时模型处于评估模式"""
        generator = Generator(small_model, char_tokenizer)
        assert not generator.model.training  # 应该处于 eval 模式

    def test_long_prompt_truncation(self, small_model, char_tokenizer):
        """测试长提示截断"""
        generator = Generator(small_model, char_tokenizer)
        # 创建一个超过 block_size 的长提示
        long_prompt = "a" * 100

        generated = generator.generate_text(
            prompt=long_prompt,
            max_new_tokens=10,
            temperature=1.0
        )

        assert generated is not None
        assert isinstance(generated, str)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
