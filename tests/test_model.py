"""
模型测试
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch

from models import GPT
from utils.config import CfgNode


class TestGPTModel:
    """GPT 模型测试类"""

    @pytest.fixture
    def model_config(self):
        """创建模型配置"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        return config

    @pytest.fixture
    def model(self, model_config):
        """创建模型实例"""
        return GPT(model_config)

    def test_model_creation(self, model):
        """测试模型创建"""
        assert model is not None
        assert model.block_size == 32

    def test_forward_shape(self, model):
        """测试前向输出 shape"""
        batch_size = 2
        seq_len = 16
        vocab_size = 100

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        logits, loss = model(x)

        assert logits.shape == (batch_size, seq_len, vocab_size)
        assert loss is None

    def test_forward_with_targets(self, model):
        """测试带目标的前向传播"""
        batch_size = 2
        seq_len = 16
        vocab_size = 100

        x = torch.randint(0, vocab_size, (batch_size, seq_len))
        y = torch.randint(0, vocab_size, (batch_size, seq_len))
        logits, loss = model(x, y)

        assert logits.shape == (batch_size, seq_len, vocab_size)
        assert loss is not None
        assert loss.ndim == 0  # 标量损失

    def test_generate_shape(self, model):
        """测试生成功能的输出 shape"""
        batch_size = 1
        seq_len = 8
        vocab_size = 100
        max_new_tokens = 10

        idx = torch.randint(0, vocab_size, (batch_size, seq_len))
        generated = model.generate(idx, max_new_tokens)

        assert generated.shape == (batch_size, seq_len + max_new_tokens)

    def test_device_movement(self, model):
        """测试设备迁移"""
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        model = model.to(device)

        x = torch.randint(0, 100, (2, 16)).to(device)
        logits, _ = model(x)

        assert logits.device.type == device

    def test_model_type_config(self):
        """测试不同模型类型的配置"""
        config = GPT.get_default_config()
        config.model_type = 'gpt-mini'
        config.vocab_size = 100
        config.block_size = 128

        model = GPT(config)
        assert model is not None

    def test_gradient_flow(self, model):
        """测试梯度流动"""
        x = torch.randint(0, 100, (2, 16))
        y = torch.randint(0, 100, (2, 16))

        logits, loss = model(x, y)
        loss.backward()

        # 检查梯度是否存在
        for name, param in model.named_parameters():
            if param.requires_grad:
                assert param.grad is not None, f"Parameter {name} has no gradient"

    def test_eval_mode(self, model):
        """测试评估模式"""
        model.eval()
        assert not model.training

        x = torch.randint(0, 100, (2, 16))
        with torch.no_grad():
            logits, _ = model(x)

        assert logits is not None
