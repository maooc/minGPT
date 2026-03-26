"""
Unit tests for GPT model.
"""

import unittest
import torch

from mingpt.models import GPT, GPTConfig


class TestGPTModel(unittest.TestCase):
    """Test cases for GPT model."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.config = GPTConfig(
            vocab_size=100,
            block_size=32,
            n_layer=2,
            n_head=4,
            n_embd=64,
        )
        self.model = GPT(self.config)
    
    def test_model_creation(self):
        """Test model can be created."""
        self.assertIsNotNone(self.model)
        self.assertEqual(self.model.config.vocab_size, 100)
        self.assertEqual(self.model.config.block_size, 32)
    
    def test_forward_pass(self):
        """Test forward pass produces correct output shape."""
        batch_size = 4
        seq_len = 16
        
        # Create input
        idx = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        
        # Forward pass
        logits, loss = self.model(idx)
        
        # Check output shape
        self.assertEqual(logits.shape, (batch_size, seq_len, self.config.vocab_size))
        self.assertIsNone(loss)  # Loss is None when targets not provided
    
    def test_forward_with_targets(self):
        """Test forward pass with targets produces loss."""
        batch_size = 4
        seq_len = 16
        
        idx = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        targets = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        
        logits, loss = self.model(idx, targets)
        
        self.assertEqual(logits.shape, (batch_size, seq_len, self.config.vocab_size))
        self.assertIsNotNone(loss)
        self.assertTrue(loss.dim() == 0)  # Scalar loss
    
    def test_generation(self):
        """Test text generation."""
        batch_size = 1
        seq_len = 10
        max_new_tokens = 5
        
        idx = torch.randint(0, self.config.vocab_size, (batch_size, seq_len))
        
        generated = self.model.generate(idx, max_new_tokens=max_new_tokens)
        
        # Check output shape
        self.assertEqual(generated.shape, (batch_size, seq_len + max_new_tokens))
    
    def test_parameter_count(self):
        """Test parameter counting."""
        n_params = self.model.count_parameters()
        self.assertGreater(n_params, 0)
        
        n_params_non_emb = self.model.get_num_params(non_embedding=True)
        self.assertGreater(n_params_non_emb, 0)
        self.assertLess(n_params_non_emb, n_params)
    
    def test_gradient_flow(self):
        """Test gradients flow through the model."""
        idx = torch.randint(0, self.config.vocab_size, (2, 8))
        targets = torch.randint(0, self.config.vocab_size, (2, 8))
        
        logits, loss = self.model(idx, targets)
        loss.backward()
        
        # Check that gradients exist
        has_grad = any(p.grad is not None for p in self.model.parameters())
        self.assertTrue(has_grad)


class TestModelConfigs(unittest.TestCase):
    """Test predefined model configurations."""
    
    def test_gpt_nano(self):
        """Test gpt-nano configuration."""
        from mingpt.models import get_model_config
        
        config = get_model_config('gpt-nano', vocab_size=100, block_size=32)
        model = GPT(config)
        
        self.assertEqual(config.n_layer, 3)
        self.assertEqual(config.n_head, 3)
        self.assertEqual(config.n_embd, 48)
    
    def test_gpt2(self):
        """Test gpt2 configuration."""
        from mingpt.models import get_model_config
        
        config = get_model_config('gpt2', vocab_size=50257, block_size=1024)
        
        self.assertEqual(config.n_layer, 12)
        self.assertEqual(config.n_head, 12)
        self.assertEqual(config.n_embd, 768)


if __name__ == '__main__':
    unittest.main()
