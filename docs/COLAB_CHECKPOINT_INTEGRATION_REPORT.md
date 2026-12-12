# Colab DenseNet-121 Checkpoint Integration Report

> **Intermediate Research Checkpoint Notice:** The integrated model checkpoint (`densenet121_full_unweighted.pt`) is an **intermediate research checkpoint** saved before finishing the full 15-epoch CheXpert training schedule (epochs 1–4 recorded in `densenet121_full_unweighted.resume.pt`, with `best_epoch=4` saved in `.pt`). It is **not** a fully trained or clinically validated diagnostic system. All outputs require review by a qualified healthcare professional.

---

## 1. Checkpoint Verification & Integrity

Both downloaded files were verified read-only and copied (preserving the original copies in Downloads and preserving prior `checkpoints/densenet121_cxr*.pt` untouched) into `backend/ml/checkpoints/`:

- **Inference Checkpoint:** `backend/ml/checkpoints/densenet121_full_unweighted.pt` (`28,466,220` bytes, SHA-256 `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8`)
- **Resume Checkpoint (Preserved):** `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` (`118,235,951` bytes, SHA-256 `96432A6110B60C7ED9F85617F6CEF9B7A1E1E99D9556C7896AB6F892636ED187`)

### Verified Metadata (`densenet121_full_unweighted.pt`)
- **Architecture:** `densenet121` (`DenseNet121CXR`, `strict=True` load, classifier shape `(14, 1024)`)
- **Model version:** `densenet121-cxr-v2.1.0-full-unweighted`
- **Verification flags:** `trained_for_cxr=True`, `pretrained_imagenet_only=False`
- **Training dataset:** `CheXpert-v1.0-small` (`U-Ignore`, `pos_weight_mode="none"`)
- **Canonical 14-label order (`CHEXPERT_LABELS`):**
  `No Finding`, `Enlarged Cardiomediastinum`, `Cardiomegaly`, `Lung Opacity`, `Lung Lesion`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`, `Pleural Effusion`, `Pleural Other`, `Fracture`, `Support Devices`
- **Preprocessing contract:** `input_size=[224, 224]`, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`
- **Epoch history recorded inside `.resume.pt`:**
  - Epoch 2 (reported intermediate milestone): `train_loss=0.281143`, `dev_loss=0.278311`, `dev_macro_auroc=0.8004`, `dev_macro_f1=0.328329`
  - Epoch 4 (`best_epoch=4` saved in `.pt`): `train_loss=0.268338`, `dev_loss=0.274511`, `dev_macro_auroc=0.807276` (with dev-tuned per-label thresholds: `precision=0.4008`, `recall_sensitivity=0.5330`, `specificity=0.8410`, `f1_score=0.4511`)

---

## 2. Files Created and Modified

- **Created:**
  - `backend/ml/checkpoints/.gitkeep`
  - `backend/ml/checkpoints/densenet121_full_unweighted.pt` (ignored by `.gitignore`)
  - `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` (ignored by `.gitignore`)
  - `docs/COLAB_CHECKPOINT_INTEGRATION_REPORT.md`
- **Modified:**
  - `backend/app/ml/checkpoint_loader.py` — Added `resolve_torch_device()` (`auto` -> CUDA when available else CPU, explicit `cuda` error handling if unavailable) and intermediate research checkpoint status message when `best_epoch` is present.
  - `backend/app/ml/inference_service.py` — Added device-aware caching key (`_cached_device`) and `resolve_torch_device()` across prediction and Grad-CAM paths while preserving singleton model caching.
  - `backend/app/core/config.py` — Updated default `MODEL_CHECKPOINT_PATH="./backend/ml/checkpoints/densenet121_full_unweighted.pt"` and `MODEL_DEVICE="auto"`.
  - `.env` and `.env.example` — Pointed `MODEL_CHECKPOINT_PATH` to `./backend/ml/checkpoints/densenet121_full_unweighted.pt` and `MODEL_DEVICE="auto"`.
  - `.gitignore` — Added `!backend/ml/checkpoints/.gitkeep` exception alongside existing `*.pt` / `*.resume.pt` exclusions.
  - `backend/tests/unit/test_ml_models_and_gradcam.py` — Added `test_resolve_torch_device_and_singleton_caching` and `test_integrated_colab_checkpoint_inference_and_gradcam`.
  - `backend/tests/integration/test_clinical_workflow_api.py` — Added `test_strict_mode_api_prediction_and_gradcam_with_colab_checkpoint`.
  - `backend/tests/unit/test_preprocessing.py` — Sorted import order cleanly for Ruff.
  - `docs/MODEL_WEIGHTS_GUIDE.md` & `README.md` — Documented checkpoint locations, device configuration, and intermediate research status.

---

## 3. Verification Results

- **Backend `pytest -v tests/unit tests/integration`:** **39 passed** (`135.32s`, zero failures/skips), verifying:
  - Device resolution (`auto`, `cpu`, unavailable explicit `cuda` guard) and singleton model caching (`load_primary_model` called once across repeated predictions + Grad-CAM).
  - Direct loading, 14-label CheXpert prediction with checkpoint dev-tuned thresholds, and Grad-CAM (`features.norm5_post_relu`) overlay generation using `densenet121_full_unweighted.pt`.
  - Full FastAPI clinical workflow (`GET /api/v1/models/status`, `POST /api/v1/xrays/upload`, `POST /api/v1/predictions`, `POST /api/v1/predictions/{id}/explanations`, and authenticated PNG retrieval).
- **Backend `ruff check app ml scripts tests ..\scripts ..\train.py`:** **All checks passed**.
- **Backend `mypy app ml scripts`:** **Success: no issues found in 60 source files**.
- **Frontend (`npm run typecheck`, `npm run lint`, `npm test`, `npm run build`):** TypeScript check, ESLint, Vitest (**8 passed**), and Vite build all succeeded.
- **Live Server Health Check:** Both `http://127.0.0.1:8000/api/v1/health` and `http://127.0.0.1:5173/api/v1/health` returned `inference_available: true` and `is_trained_model: true` under `MODEL_RUNTIME_MODE="strict"`.

---

## 4. Commands to Launch the Complete Application

```powershell
# Terminal 1 — FastAPI Backend
cd backend
.\.venv\Scripts\python.exe -u -m uvicorn app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React / Vite Frontend
cd frontend
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 5. Remaining Notes

- Local host runs on CPU (`torch.cuda.is_available() == False`); `MODEL_DEVICE="auto"` automatically uses CUDA when deployed or run on a CUDA machine.
- To finish epochs 5–15 later on Google Colab without losing progress, supply `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` to `train.py --resume`.
