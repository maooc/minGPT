"""
训练器测试
"""
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest
import torch
from torch.utils.data import Dataset, DataLoader

from models import GPT
from trainer import Trainer
from utils.config import CfgNode


class DummyDataset(Dataset):
    """虚拟数据集用于测试"""

    def __init__(self, vocab_size=100, block_size=32, size=1000):
        self.vocab_size = vocab_size
        self.block_size = block_size
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        x = torch.randint(0, self.vocab_size, (self.block_size,))
        y = torch.randint(0, self.vocab_size, (self.block_size,))
        return x, y

    def get_vocab_size(self):
        return self.vocab_size

    def get_block_size(self):
        return self.block_size


class TestTrainer:
    """Trainer 测试类"""

    @pytest.fixture
    def model_config(self):
        config = GPT.get_default_config()
        config.model_type = 'gpt-nano'
        config.vocab_size = 100
        config.block_size = 32
        return config

    @pytest.fixture
    def model(self, model_config):
        return GPT(model_config)

    @pytest.fixture
    def trainer_config(self):
        config = Trainer.get_default_config()
        config.batch_size = 4
        config.max_iters = 10
        config.num_workers = 0  # 单进程用于测试
        return config

    @pytest.fixture
    def dataset(self):
        return DummyDataset()

    def test_trainer_creation(self, trainer_config, model, dataset):
        """测试训练器创建"""
        trainer = Trainer(trainer_config, model, dataset)
        assert trainer is not None
        assert trainer.model is not None
        assert trainer.train_dataset is not None

    def test_device_setting(self, trainer_config, model, dataset):
        """测试设备设置"""
        trainer = Trainer(trainer_config, model, dataset)
        expected_device = 'cuda' if torch.cuda.is_available() else 'cpu'
        assert trainer.device == expected_device

    def test_training_loop(self, trainer_config, model, dataset):
        """测试训练循环"""
        trainer_config.max_iters = 5
        trainer_config.log_interval = 1
        trainer = Trainer(trainer_config, model, dataset)

        # 记录初始损失
        initial_loss = None

        def record_loss(trainer):
            nonlocal initial_loss
            if initial_loss is None:
                initial_loss = trainer.loss.item()

        trainer.add_callback('on_batch_end', record_loss)

        # 运行训练
        trainer.run()

        assert trainer.iter_num == 5
        # 损失应该下降
        # assert trainer.loss.item() < initial_loss  # 可能不总是成立，特别是短训练

    def test_callback_execution(self, trainer_config, model, dataset):
        """测试回调执行"""
        trainer_config.max_iters = 3
        trainer = Trainer(trainer_config, model, dataset)

        callback_called = {'on_batch_end': 0}

        def batch_end_callback(trainer):
            callback_called['on_batch_end'] += 1

        trainer.set_callback('on_batch_end', batch_end_callback)
        trainer.run()

        assert callback_called['on_batch_end'] == 3

    def test_evaluate(self, trainer_config, model, dataset):
        """测试评估功能"""
        trainer_config.max_iters = 1
        val_dataset = DummyDataset()
        trainer = Trainer(trainer_config, model, dataset, val_dataset)

        # 先运行一步训练
        trainer.run()

        # 然后评估
        val_loss = trainer.evaluate(eval_iters=2)
        assert val_loss is not None
        assert val_loss.ndim == 0  # 应该是标量

    def test_checkpoint_save_load(self, model, dataset, tmp_path):
        """测试 checkpoint 保存和加载"""
        trainer_config = Trainer.get_default_config()
        trainer_config.batch_size = 4
        trainer_config.max_iters = 2
        trainer_config.num_workers = 0

        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()

        # 保存 checkpoint
        checkpoint_path = tmp_path / "checkpoint.pt"
        trainer.save_checkpoint(str(checkpoint_path))

        assert checkpoint_path.exists()

        # 创建新的模型配置
        new_model_config = GPT.get_default_config()
        new_model_config.model_type = 'gpt-nano'
        new_model_config.vocab_size = 100
        new_model_config.block_size = 32

        # 创建新模型并加载
        new_model = GPT(new_model_config)
        new_trainer = Trainer(trainer_config, new_model, dataset)
        new_trainer.load_checkpoint(str(checkpoint_path))

        # 验证参数相同
        for (name1, param1), (name2, param2) in zip(
                model.named_parameters(),
                new_model.named_parameters()
        ):
            assert name1 == name2
            assert torch.allclose(param1, param2)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
