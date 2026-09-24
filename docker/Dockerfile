# Ultra-lean Python image for CPU-only execution (< 800 MB)
FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install minimal OS dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install Python requirements
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application source code
COPY . .

# Default command
CMD ["python", "-c", "from src.common.config import TOTAL_MODEL_PARAMS; print('Secure FL Environment Ready! Model params:', TOTAL_MODEL_PARAMS)"]
