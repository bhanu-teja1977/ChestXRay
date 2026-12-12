# Implementation Plan

**Project**: Chest X-ray Intelligence Platform – AI-Powered Clinical Decision Support System  
**Date**: 2026-12-09  

---

## Phase 1: Repository Audit & Architecture Setup (Current)
- Inspect workspace and host tooling.
- Produce `docs/INITIAL_PROJECT_AUDIT.md` and `docs/IMPLEMENTATION_PLAN.md`.
- **Acceptance Criteria**: Both documents accurately reflect inspected repo state and gaps.

## Phase 2: Environment, Database & Core Infrastructure
- Install `postgresql@16` and `redis` via Homebrew and start both services.
- Create PostgreSQL databases (`cxr_platform` and `cxr_platform_test`) with dedicated non-root local DB role configured via `.env`.
- Create `backend/.venv`, write `backend/requirements.txt`, and install required Python packages (including `pydicom`, `pytest-asyncio`, `mypy`, `ruff`).
- Initialize `.gitignore`, `.env.example`, and local `.env` (with generated secure JWT secret, never committed).
- **Acceptance Criteria**: `psql` connects to `cxr_platform` and `cxr_platform_test`; `redis-cli ping` returns `PONG`; Python imports succeed in `backend/.venv`.

## Phase 3: Backend Core, Database Schema & Authentication
- Implement SQLAlchemy 2.0 ORM models and Alembic migrations for all 9 required entities:
  - `users`, `patients`, `xray_images`, `predictions`, `prediction_results`, `explainability_artifacts`, `reports`, `reviews`, `audit_logs`
- Configure indexes, foreign keys, unique constraints, and timestamps.
- Implement security layer:
  - `bcrypt` password hashing (cost factor >= 12)
  - JWT access and refresh token generation/verification (`PyJWT`), expiration, and token revocation table/blocklist on logout & refresh rotation
  - Role-based dependencies (`ADMIN`, `HEALTHCARE_PROFESSIONAL`)
  - Protected auth endpoints: `POST /api/v1/auth/login`, `POST /api/v1/auth/refresh`, `POST /api/v1/auth/logout`, `GET /api/v1/auth/me`
- Implement CLI/seed script for deterministic non-production starter accounts (configured via env or explicit seed CLI, never hardcoded fallback secrets in app code).
- **Acceptance Criteria**: `alembic upgrade head` passes on clean PostgreSQL DB; auth endpoints pass unit and integration tests.

## Phase 4: Image Validation, Preprocessing, AI Models & Grad-CAM
- **Upload & Validation (`app/services/storage_service.py`, `app/services/image_validation.py`)**:
  - Support PNG, JPEG/JPG, and optional DICOM (`pydicom`), validating file size, magic bytes/headers, and actual decoding (`PIL.Image.verify()` + load or DICOM pixel array extraction), rejecting corrupted/spoofed files.
  - Store original images and Grad-CAM artifacts in private local storage (`backend/storage/`) served only through authenticated authorized API routes.
- **Preprocessing (`app/ml/preprocessing.py`)**:
  - Deterministic inference transform: validate dimensions/channels, convert grayscale/RGBA to 3-channel RGB cleanly, resize to 224x224 (`BILINEAR`/`BICUBIC`), normalize with ImageNet/CXR standard mean/std, convert to `torch.Tensor` (`[1, 3, 224, 224]`). No random augmentations.
- **AI Disease Detection (`app/ml/models.py`, `app/ml/inference_service.py`)**:
  - Primary model: `DenseNet121CXR` wrapping `torchvision.models.densenet121` with 14-class multi-label classification head and sigmoid probabilities.
  - Comparison model: `SwinTransformerCXR` wrapping `torchvision.models.swin_t` with 14-class head.
  - Configurable per-class thresholds + model version metadata.
  - Strict checkpoint loader verifying `trained_for_cxr` metadata and state dict compatibility.
  - Explicit runtime modes: `strict` (returns `UNAVAILABLE` if real trained CXR weights are missing — never fabricates predictions) and `integration_test` (uses deterministic fixed-seed test double clearly flagged as non-clinical test mode).
- **Grad-CAM (`app/ml/gradcam.py`)**:
  - Non-inplace safe feature hook on `DenseNet121` (`features` / `denseblock4` output before inplace ReLU issue), computing class-specific gradients with `torch.enable_grad()`.
  - Produces normalized `[0, 1]` heatmap, resizes to original image dimensions, generates heatmap & blended overlay PNGs, validates non-blank/finite/correct shape, and saves private artifacts.
- **Evaluation & Training Scripts (`ml/evaluate.py`, `ml/train.py`, `app/ml/evaluation.py`)**:
  - Real computation of AUROC, precision, recall/sensitivity, specificity, F1, macro/micro averages, confusion counts, ROC/PR curves, inference latency, and validation-set threshold tuning.
- **Acceptance Criteria**: All ML unit tests pass, including strict-mode unavailability check, test-double inference structure check, non-blank/dimension-verified Grad-CAM check, and evaluation metrics accuracy check.

## Phase 5: Complete REST APIs (`backend/app/api/v1/`)
- Patients: `POST /api/v1/patients`, `GET /api/v1/patients` (search + pagination), `GET /api/v1/patients/{id}`, `PATCH /api/v1/patients/{id}`, `GET /api/v1/patients/{id}/history`.
- X-rays: `POST /api/v1/xrays/upload`, `GET /api/v1/xrays/{id}`, `GET /api/v1/xrays/{id}/file` (authenticated binary image stream).
- Predictions: `POST /api/v1/predictions`, `GET /api/v1/predictions/{id}`, `GET /api/v1/predictions/{id}/status`, `GET /api/v1/predictions/{id}/results`.
- Explainability: `POST /api/v1/predictions/{id}/explanations`, `GET /api/v1/predictions/{id}/explanations`, `GET /api/v1/explanations/artifacts/{artifact_id}/file`.
- Reports & Review: `POST /api/v1/predictions/{id}/reports`, `GET /api/v1/reports/{id}`, `PATCH /api/v1/reports/{id}`, `POST /api/v1/reports/{id}/review`.
- Dashboard & Model Status: `GET /api/v1/dashboard/summary`, `GET /api/v1/dashboard/recent-predictions`, `GET /api/v1/models/status`.
- Optional Redis/Celery worker task support + background execution mode (`inprocess` / `celery`).
- **Acceptance Criteria**: OpenAPI docs clean, all endpoints validate inputs, enforce auth/RBAC, write audit logs, avoid leaking internal stacktraces/paths, and pass integration tests.

## Phase 6: Frontend Application (`frontend/`)
- Scaffold Vite + React + TypeScript + Tailwind CSS + React Router + Lucide React + Vitest + Testing Library + Playwright.
- Implement clinical-grade responsive UI with clear AI-assisted disclaimer banners and explicit model status / test-mode indicators:
  1. Login page (`/login`)
  2. Dashboard page (`/dashboard`)
  3. Patient listing page (`/patients`)
  4. Patient registration page (`/patients/new`)
  5. Patient details page (`/patients/:id`)
  6. X-ray upload page (`/upload`)
  7. Prediction results page (`/predictions/:id`)
  8. Grad-CAM visualization section/page (`/predictions/:id/explainability` + integrated viewer showing Original, Heatmap, Overlay, and selected class)
  9. Report review page (`/reports/:id`)
  10. Patient history page (`/patients/:id/history`)
  11. User profile page (`/profile`)
  12. Not-found page (`*`)
- Authenticated image fetching via `Authorization: Bearer <token>` blob URLs so private medical images/heatmaps never use public unauthenticated URLs.
- **Acceptance Criteria**: All routes protected appropriately, all forms validated, all API integrations live, `tsc` + `eslint` + `npm run build` succeed.

## Phase 7: Comprehensive Automated Testing
- Static checks: `ruff`, `mypy`, `python -m compileall`, `tsc --noEmit`, `eslint`, `npm run build`.
- Backend unit tests (`backend/tests/unit/`).
- Backend integration tests (`backend/tests/integration/`) using isolated PostgreSQL test DB with rollback/cleanup.
- Frontend tests (`frontend/src/**/*.test.tsx`) via Vitest + React Testing Library.
- **Acceptance Criteria**: 100% of active automated tests executed and passing.

## Phase 8: Live Service Execution, Playwright E2E & Final Report
- Start PostgreSQL, Redis, Celery worker (or verify worker), FastAPI backend, and Vite frontend dev server.
- Verify health, DB connectivity, and frontend-to-backend communication.
- Execute Playwright E2E suite (`frontend/e2e/`) covering TEST 1 through TEST 10 using synthetic patients and synthetic/authorized test phantom images generated cleanly in test fixtures (never committed as real medical scans).
- Debug and resolve any failures, rerun affected tests + production build, and write `docs/FINAL_IMPLEMENTATION_AND_TEST_REPORT.md`.
- **Acceptance Criteria**: All 10 Playwright E2E journeys pass, services verified live, final report accurately records observed metrics and honest model status.
