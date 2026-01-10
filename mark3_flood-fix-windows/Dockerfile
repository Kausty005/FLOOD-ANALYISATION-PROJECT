FROM python:3.11-slim

# Silence TensorFlow + Python logs
ENV PYTHONUNBUFFERED=1 \
  TF_CPP_MIN_LOG_LEVEL=2

WORKDIR /app

# System deps required by mediapipe / opencv / tensorflow
RUN apt-get update && apt-get install -y \
  ffmpeg \
  libsm6 \
  libxext6 \
  libglib2.0-0 \
  libgl1 \
  && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Copy dependency lock
COPY pyproject.toml uv.lock ./

# Create venv + install deps
RUN uv venv && uv sync

# Copy project source
COPY . .

# Expose Flask port if applicable
EXPOSE 5000

# Default command
CMD ["uv", "run", "app.py"]

