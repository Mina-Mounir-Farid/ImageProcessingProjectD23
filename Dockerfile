# SAM 2 interactive annotation tool (CSE 681 Project 23) -- CPU image.
# Build:  docker build -t memad160/sam2-annotool:latest .
# Test:   docker run --rm memad160/sam2-annotool:latest            (runs pytest)
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    MPLBACKEND=Agg \
    SAM2_BUILD_CUDA=0

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
        libxcb-xinerama0 \
        libxkbcommon-x11-0 \
        libdbus-1-3 \
        git \
        curl \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU PyTorch first (cached layer)
RUN python -m pip install --upgrade pip && \
    python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt requirements.lock.txt ./
RUN python -m pip install --no-cache-dir --no-build-isolation -r requirements.txt

COPY . .
RUN python -m pip install -e . --no-deps

# Bake the SAM 2.1 Hiera-Tiny checkpoint into the image so "docker run" works out of the box
RUN mkdir -p checkpoints && python scripts/download_checkpoint.py && ls -la checkpoints

CMD ["pytest", "-q"]
