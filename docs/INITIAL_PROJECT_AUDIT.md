# Initial Project Audit

**Project**: Chest X-ray Intelligence Platform – AI-Powered Clinical Decision Support System  
**Workspace**: `/Users/panugantimanikanth/Downloads/minor`  
**Audit Date**: 2026-12-09  

---

## 1. Executive Summary

A complete inspection of `/Users/panugantimanikanth/Downloads/minor` shows that the repository currently contains only Antigravity workspace bootstrap metadata and **no existing application source code, database schema, ML pipeline, tests, or infrastructure configuration**. As a result, the entire platform must be architected and implemented cleanly from scratch within this repository while satisfying all clinical decision-support, security, explainability, testing, and model-integrity requirements.

---

## 2. Existing Implementation Observed

| Path | Purpose | Status |
|---|---|---|
| `project-skills.json` | Antigravity bootstrapper metadata (`detected_stack` lists empty `languages`, `frameworks`, `databases`, `aiml`, `tooling`) | Present (metadata only) |
| `.agents/skills.json` | Local skill loader configuration | Present (metadata only) |
| `.agents/.skills-loader-state.json` | Skill loader state tracking (`activated_skills: []`) | Present (metadata only) |
| `.agents/skills/` | Empty local skills directory | Present (empty) |

### Environment Inspection Findings
- **OS**: macOS (`arm64`, macOS 27.2.1 / Darwin)
- **Git**: Not initialized (`.git` not present)
- **Python**: `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3` (Python 3.13) and `/opt/homebrew/bin/python3` (Python 3.13.2). Python 3.13 framework environment already has `fastapi 0.104.1`, `uvicorn 0.46.0`, `sqlalchemy 2.0.44`, `alembic 1.18.4`, `pydantic 2.11.4`, `torch 2.12.0`, `torchvision 0.27.0`, `pillow 11.2.1`, `opencv-python 4.13.0.92`, `scikit-learn 1.7.2`, `matplotlib 3.10.7`, `PyJWT 2.12.1`, `bcrypt 5.0.0`, `argon2-cffi 25.1.0`, `psycopg2-binary 2.9.12`, `asyncpg 0.31.0`, `redis 7.4.0`, `celery 5.6.3`, `pytest 9.2.0`, `httpx 0.28.1`, `ruff 0.13.0`, and `playwright 1.58.0`.
- **Node.js / npm**: `/opt/homebrew/bin/node` (`v24.9.0`), `/opt/homebrew/bin/npm`
- **Database / Cache / Container Services**: `postgresql`, `psql`, `redis-server`, and `docker` are **not currently installed** (`sqlite3` is present at `/usr/bin/sqlite3`). Homebrew (`brew`) is available to install `postgresql@16` and `redis`.
- **ML Checkpoints & Test Datasets**: No trained Chest X-ray model checkpoints (`.pt`/`.pth`) and no authorized de-identified Chest X-ray dataset or Playwright browser cache (`~/Library/Caches/ms-playwright` empty) exist in the repository or local Torch cache (`~/.cache/torch/hub/checkpoints` missing).

---

## 3. Module-by-Module Audit

### Working Modules
- **None** (repository only contains `.agents/` and `project-skills.json`).

### Incomplete Modules
- **None** (no partial source files exist).

### Missing Modules (All Application Modules Required)
1. **Frontend Application (`frontend/`)**: React + TypeScript + Vite + Tailwind CSS application with Login, Dashboard, Patient Listing, Patient Registration, Patient Details, X-ray Upload, Prediction Results, Grad-CAM Explainability, Report Review, Patient History, User Profile, and Not-Found pages.
2. **Backend API Service (`backend/`)**: FastAPI application with `/api/v1` routes for auth, patients, x-rays, predictions, explainability, reports, and dashboard.
3. **Database & Migrations (`backend/alembic/`)**: PostgreSQL schema and Alembic migrations covering `users`, `patients`, `xray_images`, `predictions`, `prediction_results`, `explainability_artifacts`, `reports`, `reviews`, and `audit_logs`.
4. **Authentication & RBAC**: Argon2/bcrypt password hashing, JWT access & refresh tokens with expiration, refresh token revocation/rotation or logout invalidation, `ADMIN` and `HEALTHCARE_PROFESSIONAL` role guards, and audit logging.
5. **Image Upload & Validation Pipeline**: Secure local object/file storage (`storage/`), size/magic-byte/real-decode validation for PNG, JPEG, and optional DICOM, plus authenticated file streaming (no unrestricted public static exposure of medical images).
6. **AI Preprocessing & Inference Pipeline**: Deterministic inference preprocessing (consistent grayscale/RGB normalization and 224x224 resize), DenseNet-121 primary 14-class multi-label classifier, Swin Transformer comparison model, strict checkpoint-verification guard (explicit `UNAVAILABLE` mode when trained CXR weights are absent), and controlled `integration_test` deterministic test-double mode.
7. **Evaluation Suite**: Real metric calculation (`AUROC`, precision, recall/sensitivity, specificity, F1, macro/micro averages, confusion matrix, ROC/PR curve data, inference latency, validation-only threshold tuning).
8. **Grad-CAM Explainability**: PyTorch hook-based gradient CAM over `DenseNet121` convolutional feature maps, resized normalized heatmap, colormap overlay generation, non-blank/shape validation, and authenticated artifact serving.
9. **Structured Report & Review Workflow**: Template-based AI-assisted draft report generation with required disclaimers, professional observations editing, save, approve, and reject workflows with reviewer attribution and timestamps.
10. **Testing & CI/Tooling**: Unit tests, API integration tests with isolated DB/transaction rollback, frontend component tests, Playwright E2E suite (`frontend/e2e/`), linting/typechecking configs, `.env.example`, and startup scripts.

---

## 4. Critical Bugs / Risks Identified Upfront

1. **Missing Database & Broker Services**: PostgreSQL and Redis are not installed yet on the host. Without installing and starting PostgreSQL (and Redis if async Celery workers are enabled), database-backed execution cannot run against PostgreSQL.
2. **Missing Trained Model Checkpoints**: No trained DenseNet-121 or Swin Transformer CXR checkpoint exists locally. Per clinical safety rules, the system must **never** treat random or ImageNet-only weights as a trained CXR diagnostic model; `strict` mode must explicitly report inference unavailable, while software integration/E2E verification must use a clearly labeled controlled test-double mode.
3. **Missing `pydicom` / `timm` / `aiosqlite` / `mypy` / `pytest-asyncio` / Playwright Chromium**: Noticeable gaps in Python environment packages (`pydicom`, `mypy`, `pytest-asyncio`, `email-validator`, `passlib` or direct `argon2`/`bcrypt`) and Playwright Chromium binary cache.
4. **In-Place ReLU Risk in Torchvision DenseNet-121 Grad-CAM**: `torchvision.models.densenet121` uses `F.relu(out, inplace=True)` in `DenseNet.forward()` after `features.norm5`. Registering backward hooks directly on `features.norm5` or inplace layers can raise PyTorch autograd runtime errors during Grad-CAM unless hooked safely (e.g., hooking `features.denseblock4` or cloning/non-inplace post-activation tensor inside the Grad-CAM wrapper).

---

## 5. Required Changes

1. Install and initialize PostgreSQL 16 and Redis via Homebrew (`brew install postgresql@16 redis`), start services, and create application & test databases.
2. Create an isolated Python virtual environment (`backend/.venv`) with pinned `requirements.txt` (FastAPI, Uvicorn, SQLAlchemy, Alembic, psycopg2-binary, asyncpg, Pydantic, pydantic-settings, PyJWT, bcrypt, python-multipart, torch, torchvision, Pillow, opencv-python-headless, numpy, scipy, scikit-learn, matplotlib, pydicom, celery, redis, pytest, pytest-asyncio, httpx, ruff, mypy).
3. Scaffold and implement the complete backend (`backend/`), ML evaluation/training scripts (`ml/`), React/Vite/Tailwind frontend (`frontend/`), and synthetic test fixtures (`tests/` / `backend/tests/` / `frontend/e2e/`).
4. Add `.gitignore` (ensuring medical images, checkpoints, `.env`, virtualenvs, and `node_modules` are never committed) and `.env.example` (with non-secret template defaults).
5. Run static checks, unit tests, backend integration tests, frontend tests, production build, live services, and Playwright E2E tests.

---

## 6. External Dependencies & Resources Needed

| Dependency | Purpose | Availability / Action |
|---|---|---|
| PostgreSQL 16 (`postgresql@16`) | Primary relational database | Available via Homebrew; will install and start locally |
| Redis (`redis`) | Optional broker/cache for background inference | Available via Homebrew; will install and start locally |
| Playwright Chromium browser | E2E browser testing | Will install via `npx playwright install chromium` |
| Real Trained CXR Checkpoints (`.pt`) | Authentic clinical disease probabilities for DenseNet-121 & Swin Transformer | **Not available locally** — application defaults to `UNAVAILABLE` in `strict` mode and uses an explicitly labeled deterministic test double in `integration_test` mode; instructions provided for supplying real checkpoints |
| Authorized De-identified Clinical Test Set | Real clinical AUROC/ROC/PR evaluation | **Not available locally** — synthetic unit-test arrays used to verify evaluation math; real CXR metrics marked N/A until evaluated on an authorized dataset |
