FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    ENVIRONMENT=production \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements-prod.txt /app/backend/requirements-prod.txt
RUN pip install --upgrade pip && pip install -r /app/backend/requirements-prod.txt

COPY backend/app /app/backend/app
COPY backend/alembic /app/backend/alembic
COPY backend/alembic.ini /app/backend/alembic.ini
COPY backend/scripts /app/backend/scripts
COPY reports/research /app/reports/research
COPY plots /app/plots

RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/backend/storage /app/backend/ml/checkpoints \
    && sed -i 's/\r$//' /app/backend/scripts/start_prod.sh \
    && chmod +x /app/backend/scripts/start_prod.sh \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/api/v1/health', timeout=5)"

CMD ["/app/backend/scripts/start_prod.sh"]
