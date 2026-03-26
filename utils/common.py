import os
import random
import sys
import json
from typing import Dict, Any

import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_logging(work_dir: str, config: Dict[str, Any] = None):
    os.makedirs(work_dir, exist_ok=True)
    if config is not None:
        with open(os.path.join(work_dir, 'args.txt'), 'w') as f:
            f.write(' '.join(sys.argv))
        with open(os.path.join(work_dir, 'config.json'), 'w') as f:
            json.dump(config, f, indent=4)


def get_device(device: str = 'auto') -> str:
    if device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device
