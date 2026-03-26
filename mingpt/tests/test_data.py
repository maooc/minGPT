"""
Unit tests for data module.
"""

import unittest
import torch

from mingpt.data import CharDataset, TextDataset
from mingpt.data.tokenizer import CharTokenizer


class TestCharDataset(unittest.TestCase):
    """Test cases for CharDataset."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.text = "Hello, World! This is a test."
        self.block_size = 10
        self.dataset = CharDataset(self.text, self.block_size)
    
    def test_dataset_length(self):
        """Test dataset length."""
        expected_len = len(self.text) - self.block_size
        self.assertEqual(len(self.dataset), expected_len)
    
    def test_getitem(self):
        """Test getting items from dataset."""
        x, y = self.dataset[0]
        
        # Check shapes
        self.assertEqual(x.shape, (self.block_size,))
        self.assertEqual(y.shape, (self.block_size,))
        
        # Check types
        self.assertEqual(x.dtype, torch.long)
        self.assertEqual(y.dtype, torch.long)
    
    def test_encode_decode(self):
        """Test encoding and decoding."""
        text = "Hello"
        encoded = self.dataset.encode(text)
        decoded = self.dataset.decode(encoded)
        
        self.assertEqual(decoded, text)
    
    def test_vocab_size(self):
        """Test vocabulary size."""
        unique_chars = len(set(self.text))
        self.assertEqual(self.dataset.vocab_size, unique_chars)


class TestTextDataset(unittest.TestCase):
    """Test cases for TextDataset."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.text = "Hello, World! This is a test."
        self.block_size = 10
        self.tokenizer = CharTokenizer(self.text)
        self.dataset = TextDataset(self.text, self.block_size, self.tokenizer)
    
    def test_dataset_length(self):
        """Test dataset length."""
        expected_len = max(0, len(self.tokenizer.encode(self.text)) - self.block_size)
        self.assertEqual(len(self.dataset), expected_len)
    
    def test_getitem(self):
        """Test getting items from dataset."""
        if len(self.dataset) > 0:
            x, y = self.dataset[0]
            
            # Check shapes
            self.assertEqual(x.shape, (self.block_size,))
            self.assertEqual(y.shape, (self.block_size,))


class TestCharTokenizer(unittest.TestCase):
    """Test cases for CharTokenizer."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.text = "abc"
        self.tokenizer = CharTokenizer(self.text)
    
    def test_encode(self):
        """Test encoding."""
        encoded = self.tokenizer.encode("ab")
        self.assertEqual(len(encoded), 2)
        self.assertEqual(encoded, [0, 1])
    
    def test_decode(self):
        """Test decoding."""
        decoded = self.tokenizer.decode([0, 1, 2])
        self.assertEqual(decoded, "abc")
    
    def test_call(self):
        """Test __call__ method."""
        tensor = self.tokenizer("ab", return_tensors='pt')
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, (1, 2))


if __name__ == '__main__':
    unittest.main()
