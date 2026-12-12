#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

set -a
source "$ROOT_DIR/.env"
set +a

if [[ -z "${TEST_DATABASE_URL:-}" ]]; then
  echo "TEST_DATABASE_URL must be configured in .env" >&2
  exit 1
fi

TMP_E2E_DIR="$(mktemp -d)"
BACKEND_PID=""
FRONTEND_PID=""

cleanup() {
  if [[ -n "$FRONTEND_PID" ]]; then
    kill "$FRONTEND_PID" 2>/dev/null || true
    wait "$FRONTEND_PID" 2>/dev/null || true
  fi
  if [[ -n "$BACKEND_PID" ]]; then
    kill "$BACKEND_PID" 2>/dev/null || true
    wait "$BACKEND_PID" 2>/dev/null || true
  fi
  rm -rf "$TMP_E2E_DIR"
}
trap cleanup EXIT

export DATABASE_URL="$TEST_DATABASE_URL"
export STORAGE_ROOT="$TMP_E2E_DIR/storage"
export MODEL_RUNTIME_MODE="integration_test"
export MODEL_CHECKPOINT_PATH="$TMP_E2E_DIR/nonexistent_densenet.pt"
export SWIN_CHECKPOINT_PATH="$TMP_E2E_DIR/nonexistent_swin.pt"
export CORS_ORIGINS="http://127.0.0.1:5174,http://localhost:5174"
export INFERENCE_EXECUTION_MODE="inprocess"

export E2E_USER_EMAIL="e2e.clinician@example.org"
export E2E_USER_PASSWORD="$("$ROOT_DIR/backend/.venv/bin/python" -c 'import secrets; print(secrets.token_urlsafe(18))')"
export E2E_API_BASE_URL="http://127.0.0.1:8001"
export E2E_BASE_URL="http://127.0.0.1:5174"

echo "Resetting isolated E2E test schema in cxr_platform_test..."
"$ROOT_DIR/backend/.venv/bin/python" -c '
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path("backend").resolve()))
from sqlalchemy import create_engine
from app.db.base import Base
from app.db import models  # noqa: F401
engine = create_engine(os.environ["DATABASE_URL"])
Base.metadata.drop_all(bind=engine)
Base.metadata.create_all(bind=engine)
engine.dispose()
'

echo "Provisioning ephemeral E2E clinician account..."
SEED_USER_EMAIL="$E2E_USER_EMAIL" \
SEED_USER_PASSWORD="$E2E_USER_PASSWORD" \
SEED_USER_FULL_NAME="Dr. E2E Reviewer" \
SEED_USER_ROLE="HEALTHCARE_PROFESSIONAL" \
"$ROOT_DIR/backend/.venv/bin/python" "$ROOT_DIR/backend/scripts/seed_dev.py"

echo "Starting isolated E2E FastAPI server on 127.0.0.1:8001..."
(
  cd "$ROOT_DIR/backend"
  exec "$ROOT_DIR/backend/.venv/bin/python" -m uvicorn app.main:app --host 127.0.0.1 --port 8001 --log-level warning
) >"$TMP_E2E_DIR/backend.log" 2>&1 &
BACKEND_PID=$!

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:8001/api/v1/health" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done
curl -fsS "http://127.0.0.1:8001/api/v1/health"

echo ""
echo "Starting isolated E2E Vite server on 127.0.0.1:5174..."
(
  cd "$ROOT_DIR/frontend"
  VITE_API_BASE_URL="http://127.0.0.1:8001" exec npm run dev -- --host 127.0.0.1 --port 5174 --strictPort
) >"$TMP_E2E_DIR/frontend.log" 2>&1 &
FRONTEND_PID=$!

for _ in $(seq 1 40); do
  if curl -fsS "http://127.0.0.1:5174/login" >/dev/null 2>&1; then
    break
  fi
  sleep 0.5
done

echo "Running Playwright E2E suite..."
(
  cd "$ROOT_DIR/frontend"
  npx playwright test
)
