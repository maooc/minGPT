import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig, create_dataloader
from trainer import Trainer, TrainerConfig


class TestGPTModel:
    def test_model_config_creation(self):
        config = GPTConfig(
            vocab_size=100,
            block_size=128,
            n_layer=2,
            n_head=2,
            n_embd=64,
        )
        assert config.vocab_size == 100
        assert config.block_size == 128
        assert config.n_layer == 2

    def test_model_config_from_preset(self):
        config = GPTConfig.from_preset('gpt-nano', vocab_size=100, block_size=128)
        assert config.n_layer == 3
        assert config.n_head == 3
        assert config.n_embd == 48

    def test_model_forward_shape(self):
        config = GPTConfig(
            vocab_size=100,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = GPT(config)
        
        batch_size = 4
        seq_len = 32
        x = torch.randint(0, 100, (batch_size, seq_len))
        
        logits, loss = model(x)
        
        assert logits.shape == (batch_size, seq_len, 100)

    def test_model_forward_with_targets(self):
        config = GPTConfig(
            vocab_size=100,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = GPT(config)
        
        batch_size = 4
        seq_len = 32
        x = torch.randint(0, 100, (batch_size, seq_len))
        targets = torch.randint(0, 100, (batch_size, seq_len))
        
        logits, loss = model(x, targets)
        
        assert logits.shape == (batch_size, seq_len, 100)
        assert loss is not None
        assert loss.item() > 0

    def test_model_generate_shape(self):
        config = GPTConfig(
            vocab_size=100,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = GPT(config)
        model.eval()
        
        x = torch.randint(0, 100, (1, 10))
        max_new_tokens = 20
        
        output = model.generate(x, max_new_tokens)
        
        assert output.shape == (1, 10 + max_new_tokens)

    def test_model_save_load_checkpoint(self, tmp_path):
        config = GPTConfig(
            vocab_size=100,
            block_size=64,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        model = GPT(config)
        
        checkpoint_path = str(tmp_path / "model.pt")
        model.save_checkpoint(checkpoint_path)
        
        loaded_model, _, _ = GPT.load_checkpoint(checkpoint_path)
        
        assert loaded_model.config.vocab_size == config.vocab_size
        assert loaded_model.config.n_layer == config.n_layer


class TestDataset:
    def test_char_dataset_creation(self):
        text = "hello world"
        config = CharDatasetConfig(block_size=8)
        dataset = CharDataset(config, text)
        
        assert dataset.vocab_size == len(set(text))
        assert dataset.get_block_size() == 8

    def test_char_dataset_getitem(self):
        text = "hello world! this is a test."
        config = CharDatasetConfig(block_size=8)
        dataset = CharDataset(config, text)
        
        x, y = dataset[0]
        
        assert x.shape == (8,)
        assert y.shape == (8,)
        assert x.dtype == torch.long
        assert y.dtype == torch.long

    def test_char_dataset_encode_decode(self):
        text = "hello world"
        config = CharDatasetConfig(block_size=8)
        dataset = CharDataset(config, text)
        
        encoded = dataset.encode("hello")
        decoded = dataset.decode(encoded)
        
        assert decoded == "hello"

    def test_dataloader_creation(self):
        text = "hello world! " * 100
        config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(config, text)
        
        loader = create_dataloader(dataset, batch_size=4, num_workers=0)
        
        batch = next(iter(loader))
        x, y = batch
        
        assert x.shape == (4, 16)
        assert y.shape == (4, 16)


class TestTrainer:
    def test_trainer_config(self):
        config = TrainerConfig(
            device='cpu',
            max_iters=10,
            batch_size=4,
            learning_rate=1e-3,
        )
        assert config.device == 'cpu'
        assert config.max_iters == 10

    def test_trainer_train_step(self):
        text = "hello world! " * 50
        data_config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(data_config, text)
        
        model_config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=16,
        )
        model = GPT(model_config)
        
        trainer_config = TrainerConfig(
            device='cpu',
            max_iters=5,
            batch_size=2,
            learning_rate=1e-3,
            num_workers=0,
        )
        trainer = Trainer(trainer_config, model, dataset)
        
        trainer.setup_optimizer()
        loader = create_dataloader(dataset, batch_size=2, num_workers=0, shuffle=False)
        batch = next(iter(loader))
        
        loss = trainer.train_step(batch)
        
        assert isinstance(loss, float)
        assert loss > 0

    def test_small_training_run(self, tmp_path):
        text = "hello world! " * 100
        data_config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(data_config, text)
        
        model_config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=16,
        )
        model = GPT(model_config)
        
        trainer_config = TrainerConfig(
            device='cpu',
            max_iters=10,
            batch_size=4,
            learning_rate=1e-3,
            num_workers=0,
        )
        trainer = Trainer(trainer_config, model, dataset)
        
        trainer.run()
        
        checkpoint_path = str(tmp_path / "model.pt")
        trainer.save_checkpoint(checkpoint_path)
        
        assert os.path.exists(checkpoint_path)

    def test_trainer_generate(self):
        text = "hello world! " * 50
        data_config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(data_config, text)
        
        model_config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=16,
        )
        model = GPT(model_config)
        
        trainer_config = TrainerConfig(
            device='cpu',
            max_iters=5,
            batch_size=2,
            learning_rate=1e-3,
            num_workers=0,
        )
        trainer = Trainer(trainer_config, model, dataset)
        
        prompt_tokens = torch.tensor([0, 1, 2], dtype=torch.long)
        output = trainer.generate(
            prompt_tokens=prompt_tokens,
            max_new_tokens=10,
            temperature=1.0,
            do_sample=False,
        )
        
        assert output.shape[0] == 1
        assert output.shape[1] == 13

    def test_trainer_generate_text(self):
        text = "hello world! " * 50
        data_config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(data_config, text)
        
        model_config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=16,
        )
        model = GPT(model_config)
        
        trainer_config = TrainerConfig(
            device='cpu',
            max_iters=5,
            batch_size=2,
            learning_rate=1e-3,
            num_workers=0,
        )
        trainer = Trainer(trainer_config, model, dataset)
        
        output = trainer.generate_text(
            prompt="hello",
            tokenizer=dataset,
            max_new_tokens=10,
            temperature=1.0,
            do_sample=False,
        )
        
        assert isinstance(output, str)
        assert len(output) > 5

    def test_trainer_from_checkpoint_auto_device(self, tmp_path):
        text = "hello world! " * 50
        data_config = CharDatasetConfig(block_size=16)
        dataset = CharDataset(data_config, text)
        
        model_config = GPTConfig(
            vocab_size=dataset.vocab_size,
            block_size=16,
            n_layer=1,
            n_head=1,
            n_embd=16,
        )
        model = GPT(model_config)
        
        trainer_config = TrainerConfig(
            device='cpu',
            max_iters=5,
            batch_size=2,
            learning_rate=1e-3,
            num_workers=0,
        )
        trainer = Trainer(trainer_config, model, dataset)
        trainer.run()
        
        checkpoint_path = str(tmp_path / "model.pt")
        trainer.save_checkpoint(checkpoint_path)
        
        loaded_trainer = Trainer.from_checkpoint(checkpoint_path)
        
        assert loaded_trainer.model is not None
        assert loaded_trainer.device in ['cpu', 'cuda']
        
        loaded_trainer_explicit = Trainer.from_checkpoint(checkpoint_path, device='cpu')
        assert loaded_trainer_explicit.device == 'cpu'


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
