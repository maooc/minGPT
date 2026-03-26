# minGPT

A PyTorch re-implementation of [GPT](https://github.com/openai/gpt-2), refactored for modularity, readability, and production deployment.

## 目录结构

```
minGPT/
├── data/                   # 数据处理模块
│   ├── __init__.py
│   ├── dataset.py          # CharDataset, TextDataset
│   └── dataloader.py       # DataLoader 工具
├── models/                 # 模型定义
│   ├── __init__.py
│   ├── gpt.py              # GPT, GPTConfig
│   └── blocks.py           # CausalSelfAttention, Block
├── trainer/                # 训练器
│   ├── __init__.py
│   ├── trainer.py          # Trainer, TrainerConfig
│   └── callbacks.py        # LossLogger, ModelCheckpoint, SampleGenerator
├── utils/                  # 工具函数
│   ├── __init__.py
│   ├── common.py           # set_seed, setup_logging, get_device
│   ├── config.py           # load_config, save_config
│   ├── tokenization.py     # BPETokenizer, CharTokenizer
│   ├── sampling.py         # sample, top_k_top_p_filtering
│   └── inference.py        # GPTGenerator, TextGenerator
├── scripts/                # 入口脚本
│   ├── train.py            # 训练入口
│   └── generate.py         # 生成入口
├── configs/                # YAML 配置文件
│   ├── train.yaml          # 训练配置
│   ├── test.yaml           # 测试配置
│   └── generate.yaml       # 生成配置
├── tests/                  # 自动化测试
│   ├── test_model.py       # 模型测试
│   ├── test_sampling.py    # 采样测试
│   └── test_utils.py       # 工具测试
├── train.py                # 训练入口（根目录）
├── generate.py             # 生成入口（根目录）
├── main.py                 # 统一入口
└── README.md
```

## 安装

```bash
git clone https://github.com/karpathy/minGPT.git
cd minGPT
pip install torch numpy regex pyyaml requests pytest
```

## 快速开始

### 训练模型

提供三种等效的训练方式：

```bash
# 方式一：使用根目录 train.py（推荐）
python train.py --data input.txt --output ./out/chargpt --max_iters 5000

# 方式二：使用 main.py 子命令
python main.py train --data input.txt --output ./out/chargpt --max_iters 5000

# 方式三：使用 scripts/train.py（支持配置文件）
python scripts/train.py --config configs/train.yaml --data input.txt
```

**训练参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --data | input.txt | 训练数据文件 |
| --output | ./out/chargpt | 输出目录 |
| --model_type | gpt-mini | 模型类型 (gpt-nano/gpt-micro/gpt-mini/gpt2/...) |
| --block_size | 128 | 序列长度 |
| --max_iters | 5000 | 最大迭代次数 |
| --batch_size | 64 | 批次大小 |
| --learning_rate | 5e-4 | 学习率 |
| --device | auto | 设备 (auto/cpu/cuda) |
| --compile | False | 启用 torch.compile 加速 |

### 生成文本

提供三种等效的生成方式：

```bash
# 方式一：使用根目录 generate.py（推荐）
python generate.py \
    --checkpoint ./out/chargpt/model_best.pt \
    --data input.txt \
    --prompt "Hello, world!" \
    --max_tokens 500 \
    --temperature 1.0 \
    --sample

# 方式二：使用 main.py 子命令
python main.py generate \
    --checkpoint ./out/chargpt/model_best.pt \
    --data input.txt \
    --prompt "Hello, world!" \
    --max_tokens 500

# 方式三：使用 scripts/generate.py
python scripts/generate.py \
    --checkpoint ./out/chargpt/model_best.pt \
    --data input.txt \
    --prompt "Once upon a time"
```

**生成参数说明：**

| 参数 | 默认值 | 说明 |
|------|--------|------|
| --checkpoint | 必填 | 模型 checkpoint 路径 |
| --data | input.txt | 词表数据文件 |
| --prompt | "" | 生成提示文本 |
| --max_tokens | 500 | 最大生成 token 数 |
| --temperature | 1.0 | 采样温度 |
| --top_k | 10 | Top-k 采样 |
| --sample | False | 使用采样（否则贪婪解码） |
| --device | auto | 设备 (auto/cpu/cuda) |
| --output | None | 输出文件路径 |

### 运行测试

```bash
# 方式一：使用 main.py
python main.py test

# 方式二：使用 pytest
pytest tests/ -v

# 运行特定测试
pytest tests/test_model.py -v
```

## Python API 使用

### 创建模型

```python
from models import GPT, GPTConfig

# 使用预设配置
config = GPTConfig.from_preset('gpt-mini', vocab_size=100, block_size=128)
model = GPT(config)

# 自定义配置
config = GPTConfig(
    vocab_size=100,
    block_size=128,
    n_layer=6,
    n_head=6,
    n_embd=192,
)
model = GPT(config)
```

### 训练模型

```python
from models import GPT, GPTConfig
from data import CharDataset, CharDatasetConfig
from trainer import Trainer, TrainerConfig, LossLogger, ModelCheckpoint

# 准备数据
with open('input.txt', 'r') as f:
    text = f.read()

dataset = CharDataset(CharDatasetConfig(block_size=128), text)

# 创建模型
config = GPTConfig.from_preset('gpt-mini', 
    vocab_size=dataset.vocab_size, 
    block_size=dataset.block_size
)
model = GPT(config)

# 配置训练器
trainer_config = TrainerConfig(
    device='auto',
    max_iters=5000,
    batch_size=64,
    learning_rate=5e-4,
)

trainer = Trainer(trainer_config, model, dataset)
trainer.add_callback('on_batch_end', LossLogger(log_interval=10))
trainer.add_callback('on_batch_end', ModelCheckpoint(save_dir='./out'))

# 开始训练
trainer.run()

# 保存模型
trainer.save_checkpoint('./out/model_final.pt')
```

### 推理生成

```python
from models import GPT
from data import CharDataset, CharDatasetConfig
from trainer import Trainer

# 加载数据集（用于词表）
with open('input.txt', 'r') as f:
    text = f.read()
dataset = CharDataset(CharDatasetConfig(block_size=128), text)

# 方式一：使用 Trainer 加载并生成
trainer = Trainer.from_checkpoint('./out/model_best.pt', device='cpu')
output = trainer.generate_text(
    prompt="Hello, world!",
    tokenizer=dataset,
    max_new_tokens=500,
    temperature=1.0,
    do_sample=True,
    top_k=10,
)
print(output)

# 方式二：直接使用模型
model, _, _ = GPT.load_checkpoint('./out/model_best.pt', device='cpu')
model.eval()
# ... 使用 model.generate() 生成
```

## PyTorch 2.x 支持

项目支持 PyTorch 2.x 的 `torch.compile` 特性：

```bash
# 启用 torch.compile 加速训练
python train.py --data input.txt --compile
```

```python
# 在代码中启用
trainer_config = TrainerConfig(
    use_compile=True,
    compile_mode='default',  # 或 'reduce-overhead', 'max-autotune'
)
```

## 配置文件说明

`configs/train.yaml`:

```yaml
data:
  block_size: 128

model:
  model_type: gpt-mini
  n_layer: 6
  n_head: 6
  n_embd: 192

trainer:
  device: auto
  max_iters: 5000
  batch_size: 64
  learning_rate: 5.0e-4
  use_compile: false
```

## 预设模型

| 模型类型 | 层数 | 注意力头数 | 嵌入维度 | 参数量 |
|---------|------|-----------|---------|--------|
| gpt-nano | 3 | 3 | 48 | ~0.1M |
| gpt-micro | 4 | 4 | 128 | ~0.5M |
| gpt-mini | 6 | 6 | 192 | ~2M |
| gpt2 | 12 | 12 | 768 | ~124M |
| gpt2-medium | 24 | 16 | 1024 | ~350M |
| gpt2-large | 36 | 20 | 1280 | ~774M |
| gpt2-xl | 48 | 25 | 1600 | ~1558M |

## 测试

项目包含完整的自动化测试：

- `test_model.py`: 模型前向传播、生成、checkpoint 测试
- `test_sampling.py`: 采样算法测试
- `test_utils.py`: 工具函数测试

```bash
# 运行所有测试
pytest tests/ -v

# 运行特定测试
pytest tests/test_model.py -v
```

## 原始项目

本项目基于 Andrej Karpathy 的 [minGPT](https://github.com/karpathy/minGPT) 重构，保持了核心实现的教育性和简洁性，同时增加了：

- 模块化的目录结构
- PyTorch 2.x 支持
- 完整的 checkpoint 管理
- YAML 配置文件支持
- 简洁的推理 API
- 自动化测试

## License

MIT
