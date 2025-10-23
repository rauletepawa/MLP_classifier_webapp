FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3-dev \
    libopenblas-dev \
    gfortran \
    && rm -rf /var/lib/apt/lists/*

# Upgrade pip and install build tools
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install core dependencies in order
RUN pip install --no-cache-dir \
    numpy>=1.26.0 \
    scipy>=1.15.3 \
    pandas>=2.3.1 \
    scikit-learn>=1.7.1

# Copy requirements and install remaining packages
COPY requirements.docker.txt ./
RUN grep -v -E "^(numpy|scipy|pandas|scikit-learn)==" requirements.docker.txt | pip install --no-cache-dir -r /dev/stdin

# Copy the backend source
COPY . .

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]