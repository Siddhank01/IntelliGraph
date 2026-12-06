# Dockerfile for production-graphrag API service

FROM python:3.12-slim

# Environment variables (set via docker run -e or docker-compose env_file)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    poppler-utils \
    tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

# Set work directory
WORKDIR /app

# Install Python dependencies
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy project source
COPY . .

# Expose API port
EXPOSE 8000

# Create non-root user (security best practice)
RUN useradd -m appuser
RUN chown -R appuser:appuser /app
USER appuser

# Start the API server
# Use production-grade gunicorn for better concurrency
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]