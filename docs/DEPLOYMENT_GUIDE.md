# Cloud Deployment Guide — Chest X-ray Intelligence Platform

## Architecture & Resource Requirements

Measured dual-model CPU runtime footprint (`DenseNet-121` 6.97M + `Swin-Tiny` 27.53M + Grad-CAM gradients):
- Working set: ~`773 MB`; private commit: ~`1,048 MB` (`~1.05 GB`).
- Run a **single ASGI worker** (`--workers 1` in `backend/scripts/start_prod.sh`) on at least **2 GB RAM** so weights are cached once in memory rather than duplicated.

| Component | Recommended Host (No-Cost / Lowest-Cost Viable) | Configuration |
|---|---|---|
| **Frontend (React + Vite)** | **Vercel** (`frontend/vercel.json`) | Root dir `frontend`, build `npm run build`, output `dist`, env `VITE_API_BASE_URL=<PUBLIC_BACKEND_URL>` |
| **Backend (FastAPI + PyTorch)** | **Hugging Face Spaces (Docker, 16 GB RAM)** or **Render Starter/Standard Docker** (`Dockerfile`, `render.yaml`) | Single Uvicorn worker, `ENVIRONMENT=production`, `MODEL_RUNTIME_MODE=strict`, health `/api/v1/health/ready` |
| **PostgreSQL Database** | **Supabase Managed PostgreSQL** (`sslmode=require`) | Pool size `5` / max overflow `10`, automatic Alembic `upgrade head` on startup |
| **Private File Storage** | **Supabase Private Storage Bucket** (`cxr-private-storage`, `public=false`) | Server-side authenticated REST access via `SUPABASE_SERVICE_ROLE_KEY`; streamed through FastAPI `/file` endpoints only |
| **Private Checkpoints (`.pt`)** | **Private Hugging Face Model Repo** (or persistent container volume) | Downloaded on startup via `CHECKPOINT_BOOTSTRAP_ENABLED=true` + `CHECKPOINT_DOWNLOAD_TOKEN` (`HF_TOKEN`) with strict SHA-256 verification |

---

## Required Production Secrets (Set Only in Provider Secret Managers)

Never commit real secrets to Git or place backend secrets in `VITE_*` variables:

1. `DATABASE_URL` — PostgreSQL DSN (`?sslmode=require`)
2. `JWT_SECRET_KEY` — Random secret `>= 32` characters (`python -c "import secrets; print(secrets.token_urlsafe(48))"`)
3. `CORS_ORIGINS` — Exact deployed frontend origin (e.g., `https://your-app.vercel.app`; `*` is rejected in production)
4. `STORAGE_BACKEND=supabase`, `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `SUPABASE_STORAGE_BUCKET=cxr-private-storage`
5. `CHECKPOINT_BOOTSTRAP_ENABLED=true`, `DENSENET_CHECKPOINT_URL`, `SWIN_CHECKPOINT_URL`, `CHECKPOINT_DOWNLOAD_TOKEN` (`HF_TOKEN`)
6. `REQUIRE_CHECKPOINTS_FOR_READY=true`

---

## Local Docker Compose Verification

```powershell
# Generate a local secret and run Postgres + FastAPI container locally
$env:JWT_SECRET_KEY = python -c "import secrets; print(secrets.token_urlsafe(48))"
docker compose up --build
```
