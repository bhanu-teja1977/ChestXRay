#!/usr/bin/env bash
set -euo pipefail

cd /app/backend

echo "[startup] Checking checkpoint bootstrap..."
python -m app.ml.checkpoint_bootstrap

echo "[startup] Running Alembic database migrations..."
python -m alembic upgrade head

if [[ -n "${BOOTSTRAP_ADMIN_EMAIL:-}" && -n "${BOOTSTRAP_ADMIN_PASSWORD:-}" ]]; then
  echo "[startup] Ensuring initial operator account exists..."
  python scripts/seed_dev.py \
    --email "${BOOTSTRAP_ADMIN_EMAIL}" \
    --password "${BOOTSTRAP_ADMIN_PASSWORD}" \
    --full-name "${BOOTSTRAP_ADMIN_FULL_NAME:-Clinical Operator}" \
    --role "${BOOTSTRAP_ADMIN_ROLE:-HEALTHCARE_PROFESSIONAL}"
fi

PORT_TO_BIND="${PORT:-8000}"
echo "[startup] Starting single-worker FastAPI server on 0.0.0.0:${PORT_TO_BIND}..."
exec python -m uvicorn app.main:app \
  --host 0.0.0.0 \
  --port "${PORT_TO_BIND}" \
  --workers 1 \
  --proxy-headers \
  --forwarded-allow-ips="*"
