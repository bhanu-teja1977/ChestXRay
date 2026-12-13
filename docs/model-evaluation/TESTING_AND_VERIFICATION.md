# Testing and Verification Ledger

This document records all executed verification suites, real-model inference checks, and isolated Playwright end-to-end tests supporting [FINAL_MODEL_EVALUATION_REPORT.md](FINAL_MODEL_EVALUATION_REPORT.md).

---

## 1. Checkpoint & Asset Baseline Integrity

| Asset | Purpose | Verified SHA-256 |
|---|---|---|
| `backend/ml/checkpoints/densenet121_full_unweighted.pt` | Active strict-mode DenseNet-121 checkpoint (`best_epoch=4`, `densenet121-cxr-v2.1.0-full-unweighted`) | `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8` |
| `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` | Preserved Epoch 1–4 training state & dev prediction archive | `96432A6110B60C7ED9F85617F6CEF9B7A1E1E99D9556C7896AB6F892636ED187` |
| `checkpoints/densenet121_cxr.pt` | Preserved prior local checkpoint | `ABC428484A2007DD8B8686CA1218C4C930C516E23B6DA1440938EC7391AC4D9F` |

All model checkpoints, raw datasets (`datasets/CheXpert-v1.0-small/`), and production database records (`backend/storage/cxr_platform.db`) remained unmodified across all test runs.

---

## 2. Backend Tests, Linting & Type Checking

Executed from `backend/` inside `.venv`:

| Check | Command | Observed Result |
|---|---|---|
| Complete backend test suite | `.venv\Scripts\python.exe -m pytest -v tests/unit tests/integration` | **41 passed, 0 failed, 0 skipped** (**36 unit tests + 5 API integration tests**, `74.83s`) against isolated `cxr_platform_test.db` |
| Ruff linter | `.venv\Scripts\python.exe -m ruff check app ml scripts tests ..\scripts ..\train.py` | **All checks passed** (`0` issues) |
| Mypy static type checker | `.venv\Scripts\python.exe -m mypy app ml scripts ..\scripts\prepare_8ep_extension.py ..\scripts\generate_densenet121_evaluation.py` | **Success: no issues found in 62 source files** |

Covered areas include CheXpert CSV parsing and patient-disjoint manifest splitting, `U-Ignore` zero-loss/zero-gradient masked BCE, `U-Zeros`, `ResizeWithPad(224x224)` aspect-preserving preprocessing, `evaluation.py` `-1` exclusion and single-class `None` handling, checkpoint metadata/label verification, `resolve_torch_device("auto"/"cpu"/"cuda")`, singleton `InferenceEngine` model caching, 8-epoch pre-flight safeguards, JWT/RBAC auth, and full clinical FastAPI workflows (`upload -> prediction -> Grad-CAM -> draft report -> approval/rejection -> history`).

---

## 3. Frontend Verification & Production Build

Executed from `frontend/`:

| Check | Command | Observed Result |
|---|---|---|
| TypeScript strict check | `npm run typecheck` (`tsc -b --noEmit`) | **Passed** (exit code `0`) |
| Strict Playwright config/spec TS check | `tsc.cmd --noEmit --target ES2022 --lib ES2022,DOM --module ESNext --moduleResolution bundler --strict --skipLibCheck --types node playwright.strict.config.ts e2e-strict\strict-real-model.spec.ts` | **Passed** (exit code `0`) |
| ESLint | `npm run lint` (`eslint .`) | **Passed** (exit code `0`) |
| Vitest unit & component tests | `npm test` (`vitest run`) | **8 passed** (`1` test file, `0` skipped; exercises login, protected routes, dashboard, patient CRUD, upload validation, results, Grad-CAM panel, report review, and patient history using mocked `apiClient`) |
| Production bundle build | `npm run build` (`tsc -b && vite build`) | **Passed** (`1,604` modules built into `frontend/dist/`) |

---

## 4. Direct Model Inference & Live Health Verification

1. **Real Frontal Chest X-ray Inference (In-Memory Read-Only Check):**
   - **Sample:** `datasets/CheXpert-v1.0-small/valid/patient64541/study1/view1_frontal.jpg` (`390×320` JPEG, `46,421` bytes).
   - **Result:** `DenseNet-121` (`densenet121-cxr-v2.1.0-full-unweighted`, `trained=True`, `mock=False`, `862.18 ms` CPU) produced **14** finite probabilities matching canonical `CHEXPERT_LABELS` and exact dev-tuned thresholds. Grad-CAM generated finite normalized heatmaps and valid `(390, 320)` heatmap + overlay PNGs via `features.norm5_post_relu`.
2. **Live Application Health & Console Check (`127.0.0.1:8000` / `127.0.0.1:5173`):**
   - `GET /api/v1/health` returned `200 OK`: `{"status":"ok","database":"connected","environment":"development","model_runtime_mode":"strict","inference_available":true,"is_trained_model":true}`.
   - Read-only browser check on `http://127.0.0.1:5173/` rendered `/dashboard` cleanly with `0` console errors, `0` uncaught page errors, and `0` HTTP `>= 400` responses across `38` page requests and `1` health proxy request.

---

## 5. Integration-Mode Playwright E2E (`scripts/run_e2e.ps1`)

- **Runner & Config:** [scripts/run_e2e.ps1](../../scripts/run_e2e.ps1), [frontend/playwright.config.ts](../../frontend/playwright.config.ts), [frontend/e2e/full-clinical-workflow.spec.ts](../../frontend/e2e/full-clinical-workflow.spec.ts)
- **Isolation:** Ephemeral FastAPI (`127.0.0.1:8001`, `MODEL_RUNTIME_MODE="integration_test"`), ephemeral Vite (`127.0.0.1:5174`), isolated `cxr_platform_test.db`, unique `%TEMP%\cxr_e2e_<guid>\storage`, ephemeral seeded clinician credentials.
- **Recorded Result ([frontend/test-results/.last-run.json](../../frontend/test-results/.last-run.json)):** **`"status": "passed"`**, `"failedTests": []` (`1` Playwright test covering `TEST 1` through `TEST 10`, including auth, patient creation/search, invalid vs valid upload, test-double inference, Grad-CAM, report save/approve/reject, patient history, dashboard counts, 404/logout).
- **Report Artifact:** [frontend/playwright-report/index.html](../../frontend/playwright-report/index.html)

---

## 6. Strict Real-Model Playwright E2E (`scripts/run_e2e_strict.ps1`)

- **Runner & Config:** [scripts/run_e2e_strict.ps1](../../scripts/run_e2e_strict.ps1), [frontend/playwright.strict.config.ts](../../frontend/playwright.strict.config.ts), [frontend/e2e-strict/strict-real-model.spec.ts](../../frontend/e2e-strict/strict-real-model.spec.ts)
- **Isolation:** Ephemeral FastAPI (`127.0.0.1:8002`, `MODEL_RUNTIME_MODE="strict"`, `MODEL_CHECKPOINT_PATH=backend/ml/checkpoints/densenet121_full_unweighted.pt`), ephemeral Vite (`127.0.0.1:5175`), isolated `cxr_platform_test.db`, unique `%TEMP%\cxr_e2e_strict_<guid>\storage`, ephemeral clinician credentials.
- **Recorded Result ([frontend/test-results-strict/.last-run.json](../../frontend/test-results-strict/.last-run.json)):** **`"status": "passed"`**, `"failedTests": []` (`1` full workflow test, `0` failures).
- **Evidence Verified in [strict-e2e-summary.json](../../frontend/test-results-strict/strict-real-model-Chest-X--dc266-report-and-history-workflow-chromium/evidence/strict-e2e-summary.json) & `backend_strict.out.log`:**
  - Pre-run & post-run checkpoint SHA-256 verified identical: `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8`.
  - Real login UI -> strict `Trained Ready` dashboard -> synthetic patient (`SYN-STRICT-*`) -> `POST /api/v1/xrays/upload` (`view1_frontal.jpg`, `JPEG`, `390×320`) -> `POST /api/v1/predictions` (`COMPLETED`, `runtime_mode="strict"`, `densenet121-cxr-v2.1.0-full-unweighted`, `inference_time_ms=1061.71`, all `14` finite CheXpert probabilities, top `Lung Opacity = 0.270307`) -> `POST /api/v1/predictions/{id}/explanations` (Grad-CAM `features.norm5_post_relu`, `390×320` images decoded cleanly) -> structured report created/saved/approved -> patient history verified -> logout protection verified.
  - Zero console errors, zero uncaught page errors, zero failed network requests (`ignored_browser_noise: []`).
- **Preserved Artifacts:**
  - [frontend/playwright-report-strict/index.html](../../frontend/playwright-report-strict/index.html)
  - Screenshots `01-dashboard-strict-ready.png` through `06-patient-history.png` + `trace.zip` + server logs (`backend_strict.out.log`, `backend_strict.err.log`, `frontend_strict.out.log`, `frontend_strict.err.log`) inside `frontend/test-results-strict/`.

---

## 7. Reproduction Commands

```powershell
# 1. Backend tests & static verification
cd backend
.\.venv\Scripts\python.exe -m pytest -v tests/unit tests/integration
.\.venv\Scripts\python.exe -m ruff check app ml scripts tests ..\scripts ..\train.py
.\.venv\Scripts\python.exe -m mypy app ml scripts ..\scripts\prepare_8ep_extension.py ..\scripts\generate_densenet121_evaluation.py

# 2. Frontend verification
cd ..\frontend
npm run typecheck; npm run lint; npm test; npm run build

# 3. Reproduce 4-epoch CPU FP32 evaluation reports & plots
cd ..
.\backend\.venv\Scripts\python.exe .\scripts\generate_densenet121_evaluation.py

# 4. Run isolated Windows Playwright E2E suites
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_e2e.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_e2e_strict.ps1
```
