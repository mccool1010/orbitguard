# ── Build stage ──────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /app

# Install dependencies first (better layer caching)
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

# ── Runtime stage ────────────────────────────────────────────────────
FROM python:3.11-slim

WORKDIR /app

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application code
COPY backend/ backend/
COPY ml/ ml/
COPY data/ data/
COPY frontend/ frontend/

# Create non-root user for security
RUN useradd --create-home appuser
USER appuser

# Environment defaults (override via docker run -e or .env file)
ENV HOST=0.0.0.0 \
    PORT=8000 \
    DEBUG=false \
    LOG_LEVEL=INFO \
    LLM_ENABLED=false \
    MODEL_VERSION=1.0.0 \
    EVENT_HISTORY_SIZE=100

EXPOSE 8000

# Health check using the /health endpoint
HEALTHCHECK --interval=30s --timeout=5s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

CMD ["uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000"]
