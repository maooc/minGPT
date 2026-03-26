"""
Unit tests for training module.
"""

import unittest
import tempfile
import os

import torch

from mingpt.models import GPT, GPTConfig
from mingpt.trainer import Trainer, TrainConfig
from mingpt.data import CharDataset


class TestTrainer(unittest.TestCase):
    """Test cases for Trainer."""
    
    def setUp(self):
        """Set up test fixtures."""
        # Create small model
        model_config = GPTConfig(
            vocab_size=10,
            block_size=8,
            n_layer=2,
            n_head=2,
            n_embd=32,
        )
        self.model = GPT(model_config)
        
        # Create small dataset
        text = "abcdefghij" * 100
        self.dataset = CharDataset(text, block_size=8)
        
        # Create temp directory for checkpoints
        self.temp_dir = tempfile.mkdtemp()
        
        # Create train config
        self.train_config = TrainConfig(
            device='cpu',
            batch_size=4,
            num_workers=0,
            max_iters=10,
            learning_rate=0.001,
            checkpoint_dir=self.temp_dir,
            checkpoint_interval=5,
            log_interval=5,
        )
        
        # Create trainer
        self.trainer = Trainer(
            config=self.train_config,
            model=self.model,
            train_dataset=self.dataset,
        )
    
    def test_trainer_creation(self):
        """Test trainer can be created."""
        self.assertIsNotNone(self.trainer)
        self.assertEqual(self.trainer.config.batch_size, 4)
    
    def test_train_step(self):
        """Test single training step."""
        # Get a batch
        from torch.utils.data import DataLoader
        loader = DataLoader(self.dataset, batch_size=4)
        batch = next(iter(loader))
        
        # Train step
        loss = self.trainer.train_step(batch)
        
        self.assertIsInstance(loss, float)
        self.assertGreater(loss, 0)
    
    def test_checkpoint_save_load(self):
        """Test checkpoint saving and loading."""
        # Save checkpoint
        checkpoint_path = self.trainer.save_checkpoint('test.pt')
        self.assertTrue(os.path.exists(checkpoint_path))
        
        # Modify model
        for p in self.trainer.model.parameters():
            p.data += 1.0
        
        # Load checkpoint
        self.trainer.load_checkpoint(checkpoint_path)
        
        # Clean up
        os.remove(checkpoint_path)
    
    def test_get_lr(self):
        """Test learning rate schedule."""
        # Test without decay
        lr = self.trainer.get_lr()
        self.assertEqual(lr, self.train_config.learning_rate)
        
        # Test with decay
        self.trainer.config.lr_decay = True
        self.trainer.iter_num = 0
        lr_warmup = self.trainer.get_lr()
        self.assertLess(lr_warmup, self.train_config.learning_rate)


class TestTrainConfig(unittest.TestCase):
    """Test cases for TrainConfig."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = TrainConfig()
        
        self.assertEqual(config.device, 'auto')
        self.assertEqual(config.batch_size, 64)
        self.assertEqual(config.learning_rate, 3e-4)
    
    def test_to_dict(self):
        """Test converting to dictionary."""
        config = TrainConfig()
        config_dict = config.to_dict()
        
        self.assertIsInstance(config_dict, dict)
        self.assertIn('device', config_dict)
        self.assertIn('batch_size', config_dict)
    
    def test_from_dict(self):
        """Test creating from dictionary."""
        config_dict = {
            'device': 'cpu',
            'batch_size': 32,
            'learning_rate': 0.001,
        }
        config = TrainConfig.from_dict(config_dict)
        
        self.assertEqual(config.device, 'cpu')
        self.assertEqual(config.batch_size, 32)


if __name__ == '__main__':
    unittest.main()
