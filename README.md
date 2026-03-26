# minGPT

![mingpt](mingpt.jpg)

A PyTorch re-implementation of [GPT](https://github.com/openai/gpt-2), both training and inference. minGPT tries to be small, clean, interpretable and educational, as most of the currently available GPT model implementations can a bit sprawling. GPT is not a complicated model and this implementation is appropriately about 300 lines of code. All that's going on is that a sequence of indices feeds into a [Transformer](https://arxiv.org/abs/1706.03762), and a probability distribution over the next index in the sequence comes out.

**重构版本说明**: 本版本已重构为模块化架构，支持 PyTorch 2.x，增加了更完善的训练和推理功能。

---

## 目录结构

```
minGPT/
├── configs/              # YAML 配置文件
│   ├── default_config.yaml   # 默认配置
│   ├── char_gpt.yaml         # 字符级模型配置
│   └── text_gpt.yaml         # BPE 分词器模型配置
├── data/                 # 数据处理
│   ├── dataset.py            # 数据集类（CharDataset, TextDataset）
│   └── input.txt             # 示例训练数据
├── models/               # GPT 模型定义
│   ├── activations.py        # 激活函数（NewGELU）
│   ├── attention.py          # 因果自注意力机制
│   ├── blocks.py             # Transformer 块
│   └── gpt.py                # 主 GPT 模型
├── trainer/              # 训练器
│   └── trainer.py            # Trainer 类（训练、验证、生成）
├── utils/                # 工具函数
│   ├── config.py             # 配置管理（CfgNode）
│   ├── tokenizer.py          # 分词器（BPETokenizer, CharTokenizer）
│   ├── helpers.py            # 辅助函数
│   └── logger.py             # 日志工具
├── scripts/              # 脚本模块
│   ├── train.py              # 训练逻辑
│   └── generate.py           # 生成逻辑
├── tests/                # 自动化测试
│   ├── test_model.py         # 模型测试
│   ├── test_trainer.py       # 训练器测试
│   └── test_inference.py     # 推理测试
├── main.py               # 主入口文件（支持 train/generate 子命令）
├── train.py              # 训练入口文件（直接运行）
├── generate.py           # 生成入口文件（直接运行）
├── requirements.txt      # 依赖清单
└── setup.py              # 安装配置
```

---

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 准备数据

默认使用 `data/input.txt` 作为训练数据。你可以：
- 使用自带的示例数据
- 或创建自己的数据文件（纯文本格式）

### 3. 训练模型

有三种方式可以启动训练：

**方式一：使用 main.py 子命令**
```bash
python main.py train --config configs/char_gpt.yaml
```

**方式二：直接运行根目录下的 train.py**
```bash
python train.py --config configs/char_gpt.yaml
```

**方式三：恢复训练**
```bash
python train.py --config configs/char_gpt.yaml --resume path/to/checkpoint.pt
```

**指定自定义数据文件**
```bash
python train.py --config configs/char_gpt.yaml --data path/to/your/data.txt
```

训练过程中会自动生成示例文本和保存 checkpoint 到 `work_dir/` 目录。

### 4. 生成文本

**使用 main.py 子命令**
```bash
python main.py generate --checkpoint path/to/model.pt --prompt "Once upon a time"
```

**直接运行根目录下的 generate.py**
```bash
python generate.py --checkpoint path/to/model.pt --prompt "Once upon a time"
```

**更多生成参数**
```bash
python generate.py \
    --checkpoint work_dir/model_final.pt \
    --prompt "AI 人工智能" \
    --max_tokens 500 \
    --temperature 0.8 \
    --top_k 20
```

### 5. 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 只运行模型测试
python -m pytest tests/test_model.py -v

# 只运行训练器测试
python -m pytest tests/test_trainer.py -v

# 只运行推理测试
python -m pytest tests/test_inference.py -v
```

---

## 配置说明

### 配置文件位置
所有配置文件位于 `configs/` 目录：
- `default_config.yaml` - 默认基础配置
- `char_gpt.yaml` - 字符级语言模型配置（推荐入门使用）
- `text_gpt.yaml` - BPE 分词器模型配置

### 核心配置项

```yaml
# 系统配置
system:
  seed: 42
  work_dir: work_dir
  device: auto

# 数据配置
data:
  data_path: data/input.txt
  tokenizer_type: char
  block_size: 128
  val_split: 0.1

# 模型配置
model:
  model_type: gpt-nano
  n_layer: 3
  n_head: 3
  n_embd: 48
  dropout: 0.1

# 训练配置
trainer:
  batch_size: 64
  max_iters: 2000
  learning_rate: 5e-4
  weight_decay: 0.1
  grad_norm_clip: 1.0
```

### 模型类型选择

| 模型类型 | 层数 | 头数 | 嵌入维度 | 参数数量 |
|---------|------|------|----------|----------|
| gpt-nano | 3 | 3 | 48 | ~0.1M |
| gpt-micro | 4 | 4 | 128 | ~0.5M |
| gpt-mini | 6 | 6 | 192 | ~1.5M |
| gpt2 | 12 | 12 | 768 | ~124M |

---

## 使用示例

### 训练示例

```bash
# 使用字符级配置训练
python train.py --config configs/char_gpt.yaml

# 使用更大的模型
python train.py --config configs/char_gpt.yaml model.model_type=gpt-mini
```

### 生成示例

```bash
# 基本生成
python generate.py --checkpoint work_dir/model_final.pt --prompt "Hello world"

# 更有创造力的生成
python generate.py \
    --checkpoint work_dir/model_final.pt \
    --prompt "未来的人工智能会" \
    --temperature 1.2 \
    --top_k 40

# 更保守的生成
python generate.py \
    --checkpoint work_dir/model_final.pt \
    --prompt "1 + 1 = " \
    --temperature 0.3 \
    --top_k 5
```

---

## 开发指南

### 添加新的数据集

在 `data/dataset.py` 中添加新的 Dataset 子类，实现以下方法：
```python
def __len__(self) -> int:    # 返回数据集大小
def __getitem__(self, idx):  # 返回 (x, y)
def get_vocab_size(self):    # 返回词汇表大小
def get_block_size(self):    # 返回 block 大小
```

### 修改模型架构

在 `models/` 目录下修改相应文件：
- `gpt.py` - 主模型架构
- `blocks.py` - Transformer 块结构  
- `attention.py` - 注意力机制
- `activations.py` - 激活函数

---

## 原项目信息

**note (Jan 2023)**: minGPT is in a semi-archived state. For more recent developments see [nanoGPT](https://github.com/karpathy/nanoGPT).

The original minGPT library contains three core files:
- `mingpt/model.py` - Transformer model definition
- `mingpt/bpe.py` - Byte Pair Encoder for text tokenization
- `mingpt/trainer.py` - PyTorch training boilerplate

### References

Code references:
- [openai/gpt-2](https://github.com/openai/gpt-2) Official TensorFlow implementation
- [openai/image-gpt](https://github.com/openai/image-gpt) Modern GPT-like modifications
- [huggingface/transformers](https://github.com/huggingface/transformers) Full-featured library

Papers:
- **GPT-1**: Improving Language Understanding by Generative Pre-Training
- **GPT-2**: Language Models are Unsupervised Multitask Learners  
- **GPT-3**: Language Models are Few-Shot Learners
- **Image GPT**: Generative Pretraining from Pixels

### License

MIT
