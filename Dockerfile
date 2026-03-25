# minGPT Docker Image
# Supports both training and inference modes

FROM python:3.10-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY setup.py .
COPY README.md .
COPY mingpt/ ./mingpt/

# Install Python dependencies
RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install fastapi uvicorn transformers && \
    pip install -e .

# Copy the rest of the application
COPY . .

# Create directories for models and data
RUN mkdir -p /app/models /app/data /app/out

# Expose port for API service
EXPOSE 8000

# Default command - can be overridden
# MODE environment variable controls behavior:
# - MODE=train: Run training script
# - MODE=inference: Run FastAPI server
# - MODE=demo: Run demo script
ENV MODE=inference

# Entrypoint script to handle different modes
COPY docker-entrypoint.sh /usr/local/bin/
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["inference"]
