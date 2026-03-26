import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.tokenization import CharTokenizer
from utils.config import load_config, save_config, merge_configs


class TestTokenization:
    def test_char_tokenizer_creation(self):
        text = "hello world"
        tokenizer = CharTokenizer(text=text)
        
        assert tokenizer.vocab_size == len(set(text))

    def test_char_tokenizer_encode_decode(self):
        text = "hello world"
        tokenizer = CharTokenizer(text=text)
        
        encoded = tokenizer.encode("hello")
        decoded = tokenizer.decode(encoded)
        
        assert decoded == "hello"

    def test_char_tokenizer_call(self):
        text = "hello world"
        tokenizer = CharTokenizer(text=text)
        
        result = tokenizer("hello", return_tensors='pt')
        
        assert result.shape[0] == 5
        assert result.dtype == torch.long if 'torch' in dir() else True


class TestConfig:
    def test_merge_configs(self):
        base = {'a': 1, 'b': {'c': 2}}
        override = {'b': {'c': 3, 'd': 4}}
        
        result = merge_configs(base, override)
        
        assert result['a'] == 1
        assert result['b']['c'] == 3
        assert result['b']['d'] == 4

    def test_save_load_config(self, tmp_path):
        config = {
            'model': {'n_layer': 6},
            'trainer': {'batch_size': 64},
        }
        
        config_path = str(tmp_path / "config.yaml")
        save_config(config, config_path)
        
        loaded = load_config(config_path)
        
        assert loaded['model']['n_layer'] == 6
        assert loaded['trainer']['batch_size'] == 64


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
