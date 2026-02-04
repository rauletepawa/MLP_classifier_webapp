# syntax=docker/dockerfile:1.7
FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libopenblas-dev \
    gfortran \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv for faster package management
RUN curl -LsSf https://astral.sh/uv/install.sh | UV_INSTALL_DIR=/usr/local/bin sh
ENV UV_CACHE_DIR=/root/.cache/uv

# Install core dependencies in order (cached)
RUN --mount=type=cache,target=/root/.cache/uv \
    uv pip install --system \
    numpy>=1.26.0 \
    scipy>=1.15.3 \
    pandas>=2.3.1 \
    scikit-learn>=1.7.1

# Copy requirements and install remaining packages
COPY requirements.docker.txt ./
RUN --mount=type=cache,target=/root/.cache/uv \
    grep -v -E "^(numpy|scipy|pandas|scikit-learn)==" requirements.docker.txt | uv pip install --system -r /dev/stdin

# Copy the backend source
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]