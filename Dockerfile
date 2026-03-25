# Dockerfile for minGPT
# 使用官方 Python 镜像作为基础镜像
FROM python:3.10-slim

# 设置工作目录
WORKDIR /app

# 安装系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# 复制 requirements.txt 并安装 Python 依赖
# 先复制 setup.py 和 mingpt 目录以支持 pip install -e .
COPY setup.py .
COPY mingpt/ ./mingpt/

# 安装 PyTorch 和其他依赖
RUN pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -e .

# 安装 FastAPI 和其他服务依赖
RUN pip install --no-cache-dir fastapi uvicorn transformers tqdm requests

# 复制项目代码
COPY . .

# 设置环境变量默认值
ENV MODE=inference
ENV MODEL_PATH=/app/models/model.pt
ENV DATA_PATH=/app/data/input.txt
ENV MAX_NEW_TOKENS=100
ENV TEMPERATURE=1.0
ENV TOP_K=10

# 暴露 API 端口
EXPOSE 8000

# 复制入口脚本
COPY entrypoint.sh .
RUN chmod +x entrypoint.sh

# 默认入口命令
ENTRYPOINT ["/app/entrypoint.sh"]
