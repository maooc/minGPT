"""
通用工具函数模块
"""
import random
import numpy as np
import torch


def set_seed(seed):
    """设置随机种子以保证可重复性"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device(device='auto'):
    """获取训练/推理设备"""
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def top_k_logits(logits, k):
    """
    仅保留前 k 个 logits，其余设为 -inf
    """
    v, ix = torch.topk(logits, k)
    out = logits.clone()
    out[out < v[:, [-1]]] = -float('Inf')
    return out


def sample_logits(logits, temperature=1.0, top_k=None, do_sample=True):
    """
    从 logits 中采样或取最大值
    """
    logits = logits / temperature
    if top_k is not None:
        logits = top_k_logits(logits, top_k)
    probs = torch.softmax(logits, dim=-1)
    if do_sample:
        idx_next = torch.multinomial(probs, num_samples=1)
    else:
        _, idx_next = torch.topk(probs, k=1, dim=-1)
    return idx_next
