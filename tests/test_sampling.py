import pytest
import torch
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.sampling import sample, top_k_top_p_filtering


class TestSampling:
    def test_top_k_filtering(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 0.5]])
        filtered = top_k_top_p_filtering(logits, top_k=2)
        
        assert filtered[0, 0] < 0
        assert filtered[0, 1] == 2.0
        assert filtered[0, 2] == 3.0
        assert filtered[0, 3] < 0

    def test_top_p_filtering(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
        filtered = top_k_top_p_filtering(logits, top_p=0.9)
        
        probs = torch.softmax(filtered, dim=-1)
        assert not torch.isnan(probs).any()

    def test_sample_output_shape(self):
        logits = torch.randn(1, 100)
        next_token = sample(logits, temperature=1.0)
        
        assert next_token.shape == (1, 1)
        assert 0 <= next_token.item() < 100

    def test_sample_with_top_k(self):
        logits = torch.randn(1, 100)
        next_token = sample(logits, temperature=1.0, top_k=10)
        
        assert next_token.shape == (1, 1)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
