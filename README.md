# Chest X-ray Intelligence Platform — AI-Powered Clinical Decision Support System

A research-backed, full-stack Chest X-ray clinical decision-support platform featuring **DenseNet-121** (primary model) and **Swin Transformer Tiny (`swin_t`)** (comparison model) trained on **CheXpert-v1.0-small**, with **Grad-CAM spatial explainability**, dual-model inference comparison, structured clinical reports, paired patient-level statistical benchmarking, and strict role-based security.

> **Clinical Safety & Academic Research Disclaimer:**  
> This platform is an academic engineering prototype for clinical decision **support**, **not** an autonomous medical diagnostic system. Neither checkpoint (`DenseNet-121` or `Swin-Tiny`) is clinically validated or regulatory-cleared. Every prediction probability, Grad-CAM heatmap, and draft impression must be reviewed and verified by a qualified healthcare professional.

> **IEEE Research Manuscript Status:**  
> *In preparation — not yet finalized or published.* The platform's Research & Statistics UI includes an unpublished manuscript placeholder and avoids fabricating external publication links until a verified PDF or URL is approved.

---

## 1. Platform Architecture

```text
+-----------------------------------------------------------------------------------+
|                      Frontend SPA (React 18 + TypeScript + Vite)                  |
|  Dashboard · X-ray Upload & Dual Compare · Model Comparison · Research & Plots    |
|  Grad-CAM Explainability · Structured Clinical Reports · Model Status & Thresholds |
+-----------------------------------------+-----------------------------------------+
                                          | HTTPS / REST JSON + Bearer JWT
                                          v
+-----------------------------------------------------------------------------------+
|                         FastAPI Backend (Python 3.13 + Pydantic)                  |
|  Auth/RBAC · Patients · X-rays · Predictions (/compare) · Explanations · Reports  |
|  Dashboard Live Analytics · Models Status & Allowlisted Research Plot Streaming   |
+-------------------+-----------------------------+---------------------------------+
                    |                             |
                    v                             v
+-----------------------------------+   +-------------------------------------------+
|   PostgreSQL 16 (SQLAlchemy 2 +   |   |  PyTorch Multi-Model Inference Engine     |
|   Alembic Migrations)             |   |  Thread-safe LRU cache (DenseNet & Swin)  |
|   Users, RevokedTokens, Patients, |   |  ResizeWithPad(224x224) + ImageNet norm   |
|   XrayImages, Predictions,        |   |  DenseNet Grad-CAM & Swin Spatial Grad-CAM|
|   ExplainabilityArtifacts,        |   +---------------------+---------------------+
|   Reports, Reviews, AuditLogs     |                         |
+-----------------------------------+                         v
                                        +-------------------------------------------+
                                        |  Private Confined Storage + Checkpoints   |
                                        |  backend/storage/ (non-public, UUID keys) |
                                        |  backend/ml/checkpoints/ (gitignored)     |
                                        +-------------------------------------------+
```

### Core Capabilities

- **Dual-Model Clinical Inference (`DenseNet-121` + `Swin-Tiny`):** Select DenseNet-121 (default), Swin-Tiny (`swin_t`), or run both side-by-side (`POST /api/v1/predictions/compare`) with agreement status, positive overlap, and probability deltas (`Δ`).
- **Architecture-Matched Grad-CAM:** Computes spatial class activations using non-inplace `features.norm5_post_relu` for `DenseNet-121` and reshaped spatial norm features (`backbone.features_norm_permuted`, `[B, 768, 7, 7]`) for `Swin-Tiny`, upsampled to exact radiograph resolution.
- **Research & Bootstrap Analytics:** Serves verified CPU FP32 evaluation splits (`dev` 38,132 images and held-out `official_valid` 202 images), 5,000-replicate paired patient-level bootstrap confidence intervals, and authenticated allowlisted evaluation plots.
- **Clinical Workflow & Auditability:** Patient registration, private radiograph storage (PNG, JPEG, DICOM magic-byte verified), Section A (AI Draft) vs. Section B (Clinician Observations & `APPROVED`/`REJECTED` Sign-off) reports, and immutable audit logs.
- **Strict-Mode Safety:** Refuses to synthesize fake predictions if trained checkpoints are missing under `MODEL_RUNTIME_MODE=strict`.

---

## 2. Application Screenshots (Synthetic Phantom Data Only)

All documentation screenshots below were captured against an isolated test database using a procedurally generated grayscale phantom image (`SYN-PHANTOM-001`) and synthetic demo operator (`demo.clinician@example.org`). **Zero real patient data and zero CheXpert radiographs are included.**

| View | Screenshot |
|---|---|
| **Clinical Dashboard** | ![Clinical Dashboard](docs/screenshots/01-clinical-dashboard.png) |
| **X-ray Upload & Dual Compare** | ![Dual Model Compare](docs/screenshots/02-upload-dual-compare.png) |
| **Grad-CAM Explainability** | ![Grad-CAM Explainability](docs/screenshots/03-explainability-gradcam.png) |
| **Structured Report Review** | ![Report Review](docs/screenshots/04-report-review.png) |
| **Model Comparison** | ![Model Comparison](docs/screenshots/05-model-comparison.png) |
| **Research & Statistics** | ![Research and Statistics](docs/screenshots/06-research-statistics.png) |
| **Model Status & Thresholds** | ![Model Status](docs/screenshots/07-model-status.png) |

---

## 3. Trained Model Configurations & Provenance

Both checkpoints target the canonical **14 CheXpert pathology labels** (`CHEXPERT_LABELS` in [backend/app/ml/constants.py](backend/app/ml/constants.py)), `224 × 224` aspect-ratio-preserving RGB input (`ResizeWithPad` + ImageNet normalization), masked `BCEWithLogitsLoss` under **`U-Ignore`**, and `none` positive class weighting.

| Property | DenseNet-121 (`densenet121`) — Primary | Swin Transformer Tiny (`swin_t`) — Comparison |
|---|---|---|
| **Checkpoint File** | `backend/ml/checkpoints/densenet121_full_unweighted.pt` | `backend/ml/checkpoints/swin_t_full_unweighted.pt` |
| **Model Version** | `densenet121-cxr-v2.1.0-full-unweighted` | `swin_t-cxr-vswin-t-cxr-v1.0` |
| **Parameters** | `6,968,206` (`6.97M`) | `27,530,120` (`27.53M`) |
| **Grad-CAM Target Layer** | `features.norm5_post_relu` | `backbone.features_norm_permuted` |
| **Optimizer / Initial LR** | `AdamW` / `1e-4` (weight decay `1e-4`) | `AdamW` / `5e-5` (weight decay `1e-4`, grad clip `1.0`) |
| **Training Environment** | Google Colab NVIDIA Tesla T4 (AMP FP16) | Kaggle NVIDIA Tesla T4 (AMP FP16) |
| **Best Epoch / Budget** | Epoch `4` (4 completed of 15 planned) | Epoch `8` (8-epoch schedule, `ReduceLROnPlateau`) |
| **Best Dev Masked BCE Loss** | `0.274511` | `0.308257` |
| **Checkpoint SHA-256** | `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8` | `CA603A82AA43818A9DEA6708A9281CAAC7793A1E11542B8DF9C4D45929A97965` |

> Full checkpoint sizes, external download/placement steps, and Git LFS size rationale are documented in [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md). Model weights (`.pt`, `.resume.pt`) and raw CheXpert datasets are intentionally gitignored.

---

## 4. Research Methodology & Verified Evaluation Results

### Dataset Partitioning (`CheXpert-v1.0-small`)

Manifests were generated by [scripts/prepare_chexpert.py](scripts/prepare_chexpert.py) with lateral views excluded (`32,419` total lateral studies excluded) and zero patient leakage across train/dev splits:

| Split | Radiographs | Unique Patients | Role |
|---|---:|---:|---|
| **Training (`chexpert_train_clean.csv`)** | `152,895` | `51,627` | Model optimization (`U-Ignore`) |
| **Development (`chexpert_dev_clean.csv`)** | `38,132` | `12,907` | Early stopping & per-label F1 threshold calibration |
| **Official Validation (`chexpert_official_valid_clean.csv`)** | `202` | `200` | Completely held-out final evaluation (CPU FP32) |

### Deterministic CPU FP32 Official Validation & Paired Bootstrap Summary

> **Non-Controlled Comparison Disclosure:** DenseNet-121 (`1e-4`, Epoch 4, Colab T4) and Swin-Tiny (`5e-5`, Epoch 8, Kaggle T4) differed in learning rate and training schedule. Observed metric differences reflect both architecture and training setup, **not** an isolated architecture-only ablation.

| Metric (Official Valid, 202 Frontal Images) | DenseNet-121 (Ep 4) | Swin-Tiny (Ep 8) | Difference (DenseNet − Swin) |
|---|---:|---:|---:|
| **Macro AUROC** | **0.8516** (`0.851561`) | `0.7190` (`0.718961`) | `+0.132600` (95% CI `[+0.048764, +0.157106]`) |
| **Micro AUROC** | `0.8611` (`0.861139`) | `0.8178` (`0.817834`) | `+0.043305` |
| **Macro F1-score** | **0.4294** (`0.429419`) | `0.3590` (`0.358962`) | `+0.070456` (95% CI `[+0.034019, +0.108669]`) |
| **Macro Precision** | `0.4802` (`0.480164`) | `0.3850` (`0.385028`) | `+0.095136` |
| **Macro Sensitivity / Recall** | `0.4570` (`0.457021`) | `0.4024` (`0.402384`) | `+0.054637` |
| **Macro Specificity** | `0.9008` (`0.900836`) | `0.8494` (`0.849439`) | `+0.051397` |
| **Mean Inference Latency (CPU)** | `77.81 ms` | `106.44 ms` | `-28.63 ms` |

- **Statistical Methodology:** 5,000-replicate paired patient-level bootstrap resampling across the `200` unique official validation patients (`seed=42`, [reports/research/paired_bootstrap_summary.json](reports/research/paired_bootstrap_summary.json)).
- **Rare-Label & Shift Limitations:** On the 202-image official validation set, `Fracture` has `0` positive cases (`AUROC = N/A`), and `Lung Lesion` and `Pleural Other` have `1` positive case each. Disease prevalence differs sharply between training (`Enlarged Cardiomediastinum`: `5.07%`) and official validation (`51.98%`).

---

## 5. Grad-CAM & Clinical Safety Limitations

- **Spatial Attribution Only:** Grad-CAM visualizes coarse gradient-weighted spatial feature maps (`7×7` before bilinear upsampling to original radiograph dimensions). Heatmaps highlight regions influencing class logits and **do not perform lesion segmentation or clinical localization**.
- **Single-Center & Label Uncertainty:** Checkpoints were trained solely on CheXpert (`CheXpert-v1.0-small`) under automated NLP-extracted labels; multi-hospital external validation and prospective reader studies have not been performed.
- **Human-in-the-Loop Requirement:** The UI and API strictly separate AI-generated drafts (`Section A`) from Healthcare Professional review (`Section B`). Final clinical impressions require clinician verification.

---

## 6. Installation & Setup (Windows 11 / PowerShell 5.1 & macOS/Linux)

### Prerequisites

- **Python 3.13** (`backend/.venv`)
- **Node.js 22+ / npm** (`frontend`)
- **PostgreSQL 16** (with two databases: `cxr_platform` and isolated test DB `cxr_platform_test`)
- *(Optional)* **Redis 8+** (only if `INFERENCE_EXECUTION_MODE="celery"`; default is `inprocess`)

### Step-by-Step Setup (Windows PowerShell)

```powershell
# 1. Create environment configuration from template (never commit .env)
Copy-Item .env.example .env

# Generate a strong >=32-char JWT secret and update .env:
python -c "import secrets; print(secrets.token_urlsafe(48))"
# Edit .env and set DATABASE_URL, TEST_DATABASE_URL (cxr_platform_test), and JWT_SECRET_KEY.

# 2. Create backend virtual environment and install dependencies
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt

# 3. Apply database migrations & create an operator account
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe scripts\seed_dev.py `
  --email "clinician@example.org" `
  --password "ReplaceWithStrongPassword!" `
  --full-name "Dr. Clinical Operator" `
  --role HEALTHCARE_PROFESSIONAL

# 4. Install frontend dependencies
cd ..\frontend
npm install
```

### Placing Model Checkpoints

Copy `densenet121_full_unweighted.pt` and `swin_t_full_unweighted.pt` into `backend/ml/checkpoints/` and verify SHA-256 digests per [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md).

---

## 7. Startup Commands

### Windows (PowerShell 5.1)

**Terminal 1 — FastAPI Backend (`http://127.0.0.1:8000`):**
```powershell
cd backend
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

**Terminal 2 — React + Vite Frontend (`http://127.0.0.1:5173`):**
```powershell
cd frontend
npm.cmd run dev -- --host 127.0.0.1 --port 5173
```

### macOS / Linux

```bash
# Quick combined script or individual terminals:
./scripts/start_app.sh

# Or manually:
cd backend && .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
cd frontend && npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 8. REST API Reference (`/api/v1`)

All endpoints except `/api/v1/health`, `/api/v1/auth/login`, and `/api/v1/auth/refresh` require `Authorization: Bearer <access_token>` (`ADMIN` or `HEALTHCARE_PROFESSIONAL` role). Interactive OpenAPI documentation is available locally at `http://127.0.0.1:8000/docs`.

| Group | Method & Path | Purpose |
|---|---|---|
| **Health** | `GET /api/v1/health` | Database connectivity (`SELECT 1`), runtime mode, primary inference readiness |
| **Auth** | `POST /api/v1/auth/login` | Authenticate email/password, return access + refresh JWT pair |
| | `POST /api/v1/auth/refresh` | Rotate refresh token & issue new JWT pair |
| | `POST /api/v1/auth/logout` | Revoke access & refresh tokens (`revoked_tokens` table) |
| | `GET /api/v1/auth/me` | Return authenticated operator profile |
| | `POST /api/v1/auth/users` | Create operator account (**ADMIN only**) |
| **Patients** | `POST /api/v1/patients` | Register patient (`mrn`, `full_name`, `date_of_birth`, `sex`, optional notes) |
| | `GET /api/v1/patients?q=&page=1&page_size=20` | Search & paginate permitted patient registry |
| | `GET /api/v1/patients/{patient_id}` | Fetch patient record |
| | `PATCH /api/v1/patients/{patient_id}` | Update patient demographics or clinical notes |
| | `GET /api/v1/patients/{patient_id}/history` | Chronological X-rays, predictions, Grad-CAMs, and reports |
| **X-rays** | `POST /api/v1/xrays/upload` | Multipart upload (`patient_id`, `file`, optional `view_position`, `clinical_indication`, `study_date`) |
| | `GET /api/v1/xrays/{xray_id}` | Retrieve image metadata and SHA-256 checksum |
| | `GET /api/v1/xrays/{xray_id}/file` | Stream private radiograph bytes (`Cache-Control: private, no-store`) |
| **Predictions** | `POST /api/v1/predictions` | Run single-model inference (`xray_image_id`, `model_architecture`: `densenet121` \| `swin_t`) |
| | `POST /api/v1/predictions/compare` | Execute both DenseNet-121 and Swin-Tiny side-by-side (`xray_image_id`) |
| | `GET /api/v1/predictions/{prediction_id}` | Full prediction record & 14 sorted pathology probabilities |
| | `GET /api/v1/predictions/{prediction_id}/status` | Lightweight inference status payload |
| | `GET /api/v1/predictions/{prediction_id}/results` | 14 probability/threshold/classification rows |
| **Explainability** | `POST /api/v1/predictions/{prediction_id}/explanations` | Generate/fetch Grad-CAM heatmap & overlay (`disease_label`, `force_regenerate`) |
| | `GET /api/v1/predictions/{prediction_id}/explanations` | List Grad-CAM artifacts for prediction |
| | `GET /api/v1/explanations/artifacts/{artifact_id}/file?variant=heatmap\|overlay` | Stream private Grad-CAM PNG (`heatmap` or `overlay`) |
| **Reports** | `POST /api/v1/predictions/{prediction_id}/reports` | Generate structured AI draft report with attached explainability refs |
| | `GET /api/v1/reports/{report_id}` | Retrieve structured report & review log |
| | `PATCH /api/v1/reports/{report_id}` | Save clinician `professional_observations` / `title` |
| | `POST /api/v1/reports/{report_id}/review` | Submit formal `APPROVED` or `REJECTED` review with comments |
| **Dashboard** | `GET /api/v1/dashboard/summary` | Live DB counts, model status, model usage, live 14-label disease distribution |
| | `GET /api/v1/dashboard/recent-predictions?limit=10` | Recent prediction queue |
| **Models & Research** | `GET /api/v1/models/status` | Runtime metadata, params, best epochs, Grad-CAM target layers & thresholds |
| | `GET /api/v1/models/research-summary` | Verified CheXpert stats, evaluation tables, training curves, bootstrap CIs, plots |
| | `GET /api/v1/models/research-plots/{plot_key}` | Stream allowlisted evaluation PNG (`7` fixed plot keys; blocks arbitrary paths) |

### API Request Examples

```bash
# 1. Authenticate
curl -s -X POST http://127.0.0.1:8000/api/v1/auth/login \
  -H "Content-Type: application/json" \
  -d '{"email":"clinician@example.org","password":"YOUR_PASSWORD"}'

# 2. Run single-model inference (densenet121 or swin_t)
curl -s -X POST http://127.0.0.1:8000/api/v1/predictions \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"xray_image_id":"<UUID>","model_architecture":"densenet121"}'

# 3. Run dual-model side-by-side comparison
curl -s -X POST http://127.0.0.1:8000/api/v1/predictions/compare \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"xray_image_id":"<UUID>"}'

# 4. Generate architecture-matched Grad-CAM
curl -s -X POST http://127.0.0.1:8000/api/v1/predictions/<PREDICTION_UUID>/explanations \
  -H "Authorization: Bearer $ACCESS_TOKEN" \
  -H "Content-Type: application/json" \
  -d '{"disease_label":"Cardiomegaly","force_regenerate":false}'
```

---

## 9. Testing & Quality Assurance

```powershell
# Backend lint, strict typing, and full pytest suite (from backend/)
cd backend
.\.venv\Scripts\ruff.exe check app tests ml scripts
.\.venv\Scripts\mypy.exe app
.\.venv\Scripts\python.exe -m pytest -q

# Frontend strict TypeScript, ESLint, Vitest, and Vite production build (from frontend/)
cd ..\frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd test
npm.cmd run build

# Isolated integration-mode Playwright E2E (uses cxr_platform_test, ports 8001/5174)
cd ..
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_e2e.ps1"

# Isolated strict-mode real DenseNet-121 Playwright E2E (uses cxr_platform_test, ports 8002/5175)
powershell.exe -NoProfile -ExecutionPolicy Bypass -File ".\scripts\run_e2e_strict.ps1"
```

---

## 10. Related Technical Documentation

- [docs/MODEL_PROVENANCE.md](docs/MODEL_PROVENANCE.md) — SHA-256 checkpoint provenance, Git LFS analysis, external weight installation
- [docs/SECURITY_AND_PRIVACY_AUDIT.md](docs/SECURITY_AND_PRIVACY_AUDIT.md) — Auth, RBAC, upload validation, private storage, allowlist streaming, and deployment hardening
- [docs/model-evaluation/FINAL_MODEL_EVALUATION_REPORT.md](docs/model-evaluation/FINAL_MODEL_EVALUATION_REPORT.md) — Detailed DenseNet-121 baseline & CheXpert metrics
- [docs/model-evaluation/TESTING_AND_VERIFICATION.md](docs/model-evaluation/TESTING_AND_VERIFICATION.md) — Test harness & verification matrix
- [docs/MODEL_WEIGHTS_GUIDE.md](docs/MODEL_WEIGHTS_GUIDE.md) — Checkpoint schema, preprocessing, and dataset access
