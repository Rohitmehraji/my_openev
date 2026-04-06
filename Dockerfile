# Dockerfile — Medical Triage OpenEnv Environment
# Compatible with Hugging Face Spaces (port 7860)

ARG BASE_IMAGE=python:3.11-slim
FROM ${BASE_IMAGE}

# System dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/env

# Install Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt && rm /tmp/requirements.txt

# Copy environment code
COPY . /app/env/

# Set PYTHONPATH so both bare and relative imports work
ENV PYTHONPATH=/app/env

# Health check
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

EXPOSE 7860

# Run FastAPI server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]
