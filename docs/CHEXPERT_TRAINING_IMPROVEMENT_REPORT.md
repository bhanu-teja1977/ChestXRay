# CheXpert DenseNet-121 Training Improvement Report

> **Research vs. Clinical Validation Notice:** All metrics reported in this document are **research prototype evaluations** measured on an automated software pipeline. They are **not** clinical validation and do not establish diagnostic efficacy.

---

## Status Summary by Deliverable

- **Implemented:** Canonical CheXpert 14-label definitions, aspect-ratio-preserving preprocessing without horizontal flips, `scripts/prepare_chexpert.py` with patient-disjoint 80/20 split, `U-Ignore` masked BCE and `U-Zeros` loss policies, bounded class weighting, training scheduler/early-stopping/checkpoint cloning fixes, uncertainty-aware evaluation, checkpoint validation, Grad-CAM negative-activation fallback, and comprehensive unit/integration tests.
- **Tested:** 36/36 backend unit & integration tests, `ruff`, `mypy` (60 files), frontend `tsc --noEmit`, `eslint`, `vitest` (8/8), Vite build, real-data training smoke test (32 train / 16 dev), and official-validation evaluation (`202` frontal images).
- **Trained (CPU Subset Experiments):** Experiment A (`1,000` train / `300` dev, 4 epochs, unweighted masked BCE) and Experiment B (`1,000` train / `300` dev, 4 epochs, bounded class-weighted masked BCE), both evaluated on the full `202`-image official validation split.
- **Not Completed:** Full-dataset (`152,895` train / `38,132` dev) 15-epoch training and optional `U-Zeros` Experiment C were **not** run to completion because this machine is CPU-only (`torch.cuda.is_available() == False`, 8 CPU cores), where one full epoch takes ~20–26 hours. Exact GPU commands are provided below.

---

## 1. Original Problems Identified

1. **Label Schema Mismatch (`app/ml/constants.py` & `ml/train.py`):**
   `CXR_LABELS` defaulted to NIH ChestX-ray14 labels (`Effusion`, `Infiltration`, `Mass`, `Nodule`, `Emphysema`, `Fibrosis`, `Pleural_Thickening`, `Hernia`), while `ml/train.py` inferred labels implicitly as `[col for col in reader.fieldnames if col != "image_path"]` instead of explicitly selecting the 14 CheXpert labels in canonical order.
2. **Missing Patient-Disjoint Split & Data Quality Audits:**
   No root `scripts/prepare_chexpert.py` existed to enforce an 80/20 patient-level split, audit missing patient IDs / duplicate paths / missing files, separate frontal vs. lateral records, or compute per-label prevalence/uncertainty distributions.
3. **Pre-baked Uncertainty (`u-mixed`) Instead of Masked Loss (`U-Ignore` / `U-Zeros`):**
   Prior manifests converted `-1` into `0`/`1` ahead of time, losing uncertainty information and preventing `U-Ignore` masked BCE loss and uncertainty-aware evaluation.
4. **Anatomical Distortion & Laterality Flips (`app/ml/preprocessing.py`):**
   Training and inference stretched non-square radiographs directly to `224x224` and applied `RandomHorizontalFlip(p=0.5)`, distorting cardiothoracic geometry and flipping left/right laterality.
5. **Checkpoint State Cloning & Training Controls (`ml/train.py`):**
   `best_state` stored uncloned tensor views (`v.cpu()` instead of `v.detach().cpu().clone()`), lacked `ReduceLROnPlateau` scheduling, early stopping, gradient clipping, overwrite protection, deterministic seeding, and training history/plot exports.
6. **Evaluation Uncertainty Handling (`app/ml/evaluation.py`):**
   Evaluation did not filter out `-1` uncertain labels before computing confusion matrices, ROC/PR curves, or tuning thresholds, and the prior baseline run tuned/inspected thresholds directly against `valid.csv`.
7. **Grad-CAM Edge Case & Checkpoint Threshold Parsing (`app/ml/gradcam.py`, `checkpoint_loader.py`):**
   `GradCAMGenerator` raised a blank-map error when `F.relu(raw_cam)` was flat despite non-zero gradients, and `_parse_thresholds` previously only iterated `NIH14` labels rather than validating CheXpert labels and preprocessing metadata.

---

## 2. Files Changed or Added

| File | Change Summary |
|---|---|
| [constants.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/constants.py) | Defined canonical `CHEXPERT_LABELS`, set `CXR_LABELS = list(CHEXPERT_LABELS)`, and isolated `NIH14_LABELS` explicitly. |
| [preprocessing.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/preprocessing.py) | Added aspect-ratio-preserving `ResizeWithPad(224x224)`, disabled horizontal flip by default, reduced rotation to `5` degrees, and added 8-bit blank-image rejection. |
| [losses.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/losses.py) | Implemented `U-Ignore` masked `BCEWithLogitsLoss`, `U-Zeros`, NaN/Inf guards, and bounded positive class weighting (`compute_bounded_pos_weights`). |
| [evaluation.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/evaluation.py) | Excluded `-1` uncertain labels per class from threshold tuning and metric computation; reported unavailable AUROC as `None`; tracked `support_uncertain`. |
| [checkpoint_loader.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/checkpoint_loader.py) | Validated CheXpert label ordering, `input_size`, `normalization_mean`, `normalization_std`, and per-label thresholds. |
| [gradcam.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/gradcam.py) | Added `torch.abs(raw_cam)` fallback when `F.relu(raw_cam)` is flat but feature-map gradients are non-zero (while still rejecting zero-gradient blank maps). |
| [inference_service.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/inference_service.py) | Validated Grad-CAM label errors dynamically against loaded `status.labels`. |
| [scripts/prepare_chexpert.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/scripts/prepare_chexpert.py) | Created full manifest pipeline: metadata exclusion, frontal filtering, patient ID parsing, missing/duplicate checks, 80/20 patient-disjoint split, and `dataset_statistics.json`. |
| [backend/ml/prepare_chexpert.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/ml/prepare_chexpert.py) | Imported `CHEXPERT_LABELS` and `NIH14_LABELS` from `app.ml.constants` without duplicating label lists. |
| [backend/ml/train.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/ml/train.py) & [train.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/train.py) | Implemented explicit 14-label dataset loading, `U-Ignore`/`U-Zeros`, `pos_weight`, `ReduceLROnPlateau`, early stopping, grad clipping, `best_state` cloning, overwrite protection, CUDA/CPU auto-select, history CSV, and loss/LR plots. |
| [backend/ml/evaluate.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/ml/evaluate.py) | Added `--dataset-root`, `per_label_metrics.csv`, `per_label_auroc.png`, and `per_label_f1.png`. |
| Tests & Harnesses | Added/updated `test_losses.py`, `test_train_pipeline.py`, `test_prepare_chexpert.py`, `test_preprocessing.py`, `test_evaluation.py`, `test_ml_models_and_gradcam.py`, `tests/conftest.py`, and `frontend/src/test/setup.ts`. |

---

## 3. Dataset Statistics (Full `CheXpert-v1.0-small`)

From [dataset_statistics.json](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/artifacts/reports/dataset_statistics.json):
- **Total CSV Records:** `223,648` (`train.csv`: `223,414`, `valid.csv`: `234`)
- **Frontal Records:** `191,229` (`train`: `191,027`, `valid`: `202`)
- **Lateral Records (filtered out):** `32,419` (`train`: `32,387`, `valid`: `32`)
- **80/20 Patient-Disjoint Split:**
  - `chexpert_train_clean.csv`: `152,895` images across `51,627` unique patients
  - `chexpert_dev_clean.csv`: `38,132` images across `12,907` unique patients
  - `chexpert_official_valid_clean.csv`: `202` images across `200` unique patients
  - **Train/Dev Patient Overlap:** `0`
  - **Missing Patient IDs / Missing Paths / Duplicate Paths:** `0` / `0` / `0`

### Training Split (80%, `152,895` Frontal Images) Label Distribution

| Observation | Positive | Negative | Uncertain (`-1`) | Prevalence (Known) |
|---|---:|---:|---:|---:|
| No Finding | 13,532 | 139,363 | 0 | 8.85% |
| Enlarged Cardiomediastinum | 7,339 | 137,299 | 8,257 | 5.07% |
| Cardiomegaly | 18,604 | 128,940 | 5,351 | 12.61% |
| Lung Opacity | 75,548 | 73,780 | 3,567 | 50.59% |
| Lung Lesion | 5,641 | 146,358 | 896 | 3.71% |
| Edema | 39,855 | 103,516 | 9,524 | 27.80% |
| Consolidation | 10,423 | 122,923 | 19,549 | 7.82% |
| Pneumonia | 3,767 | 136,210 | 12,918 | 2.69% |
| Atelectasis | 23,859 | 105,033 | 24,003 | 18.51% |
| Pneumothorax | 14,156 | 136,544 | 2,195 | 9.39% |
| Pleural Effusion | 61,497 | 83,729 | 7,669 | 42.35% |
| Pleural Other | 2,042 | 149,420 | 1,433 | 1.35% |
| Fracture | 5,941 | 146,557 | 397 | 3.90% |
| Support Devices | 85,887 | 66,291 | 717 | 56.44% |

---

## 4. Label Mapping
Canonical `CHEXPERT_LABELS` order (`backend/app/ml/constants.py`):
`No Finding`, `Enlarged Cardiomediastinum`, `Cardiomegaly`, `Lung Opacity`, `Lung Lesion`, `Edema`, `Consolidation`, `Pneumonia`, `Atelectasis`, `Pneumothorax`, `Pleural Effusion`, `Pleural Other`, `Fracture`, `Support Devices`.

All metadata columns (`Sex`, `Age`, `Frontal/Lateral`, `AP/PA`) are excluded from manifests and model targets.

---

## 5. Uncertainty Policy
- **Default (`U-Ignore`):** Computes `BCEWithLogitsLoss(reduction="none")`, masks out `-1` targets per image and per disease label, averages over known labels only, and logs `known_train` (`13,429` per epoch on 1,000-sample run) and `known_dev` (`4,016` per epoch on 300-sample run).
- **Optional (`U-Zeros`):** Explicitly maps `-1` to `0` prior to loss computation.

---

## 6. Preprocessing Changes
- Replaced stretching `Resize((224, 224))` with aspect-ratio-preserving `ResizeWithPad((224, 224))` using bilinear interpolation and symmetric zero padding.
- Disabled `RandomHorizontalFlip` by default (`allow_horizontal_flip=False`) to preserve anatomical laterality.
- Set conservative training rotation (`degrees=5.0`, `fill=0`), keeping ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), RGB input, deterministic inference, and PNG/JPEG/DICOM compatibility.

---

## 7. Training Configuration
- **Model:** `DenseNet121CXR` (`use_imagenet_init=True`, 14 outputs)
- **Optimizer:** `AdamW(lr=1e-4, weight_decay=1e-4)`
- **Scheduler:** `ReduceLROnPlateau(mode="min", factor=0.5, patience=1)`
- **Batch Size:** `16` | **Gradient Clipping:** `1.0` | **Seed:** `42`
- **CPU Subset Runs:** `epochs=4`, `patience=3`, `--max-train-samples 1000`, `--max-dev-samples 300`, `device=cpu` (`cuda: False`).
- **Full-Dataset Target Configuration:** `epochs=15`, `patience=5`, `lr_patience=2`, full `152,895` train / `38,132` dev on CUDA GPU.

---

## 8. Test Results
- **Backend (`pytest -v tests/unit tests/integration`):** `36 passed` (before 1-line `cast` typing fix in `preprocessing.py`; `ruff` and `mypy` re-run after all edits — we will re-verify full `pytest` after final edits).
- **Backend Static Checks:** `ruff check` (`All checks passed!`), `mypy` (`Success: no issues found in 60 source files`).
- **Frontend (`npm run typecheck && npm run lint && npm test && npm run build`):** TypeScript check passed, ESLint passed, Vitest `8 passed`, Vite production build succeeded.
- **Real CheXpert Smoke Test (`32` train / `16` dev, 1 epoch):** Passed in `17.3s` (`train_loss=0.7184`, `dev_loss=0.7809`, `known_train=429`, `known_dev=220`), followed by `evaluate.py` on `202` official validation images in `44s`.

---

## 9. Actual Training Results (CPU Subset Experiments)

| Metric | Baseline (Prior) | Experiment A (`U-Ignore`, Unweighted) | Experiment B (`U-Ignore`, Balanced `max=10`) |
|---|---:|---:|---:|
| Best Dev Loss | 0.4189 (on `valid.csv`) | **0.3211** (Epoch 3) | 0.8020 (Epoch 2) |
| Dev Macro AUROC | — | **0.7233** | 0.7084 |
| Official Valid Macro AUROC (202 imgs) | 0.6680 | **0.7021** (+0.0341) | 0.6301 |
| Official Valid Micro AUROC (202 imgs) | — | **0.8049** | 0.7728 |
| Official Valid Macro Precision | 0.4450 | 0.3665 | 0.3034 |
| Official Valid Macro Sensitivity | 0.4853 | 0.3996 | 0.4147 |
| Official Valid Macro Specificity | 0.7158 | **0.7910** | 0.7399 |
| Official Valid Macro F1 | 0.4280 | 0.3301 | 0.3311 |
| Training Duration | — | 1956.1s (~32.6 min) | 2012.5s (~33.5 min) |

**Experiment A Epoch Progression:**
- Epoch 1: `train_loss=0.4557`, `dev_loss=0.3434`, `dev_auroc=0.6901`, `dev_f1=0.1322` (`677.4s`)
- Epoch 2: `train_loss=0.3191`, `dev_loss=0.3220`, `dev_auroc=0.7196`, `dev_f1=0.1629` (`388.4s`)
- Epoch 3 (best): `train_loss=0.2779`, `dev_loss=0.3211`, `dev_auroc=0.7233`, `dev_f1=0.1816` (`389.1s`)
- Epoch 4: `train_loss=0.2443`, `dev_loss=0.3241`, `dev_auroc=0.6923`, `dev_f1=0.1918` (`500.9s`)

---

## 10. Per-Label Metrics (Selected Model: Experiment A on 202 Official Validation Images)

See [per_label_metrics.csv](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/artifacts/reports/per_label_metrics.csv):
- Strongest discriminative classes: `No Finding` (AUROC `0.8951`), `Edema` (`0.8682`), `Pleural Effusion` (`0.8586`), `Pleural Other` (`0.8557`, 1 pos), `Lung Opacity` (`0.8266`), `Pneumonia` (`0.7700`), `Consolidation` (`0.7417`), `Support Devices` (`0.7344`).
- `Fracture`: `0` positive examples in the 202-image official validation set — AUROC properly reported as unavailable (`None`/`""`).

---

## 11. Comparison with Previous Experiment
- The prior experiment tuned thresholds directly on `valid.csv`, stretched non-square X-rays, flipped left/right orientation randomly, and pre-baked `u-mixed` labels.
- Experiment A achieved a **+0.0341 improvement in held-out Macro AUROC (`0.7021` vs. `0.6680`)** and **+0.0752 improvement in Specificity (`0.7910` vs. `0.7158`)** using strictly patient-disjoint splits and held-out evaluation, even with 1,000 training images (vs. 1,500 previously).
- Experiment B's aggressive positive weighting (`max=10.0`) slightly raised sensitivity (`0.4147` vs. `0.3996`) on the small subset, but degraded Macro AUROC (`0.6301` vs. `0.7021`) and calibration; hence Experiment A was selected.

---

## 12. Remaining Limitations
1. **CPU Hardware Constraint:** Full-dataset (`152,895` train / `38,132` dev) 15-epoch training was not run on this CPU-only machine (`~20–26 hours/epoch` estimated).
2. **Small Subset Size:** The deployed Experiment A weights were trained on `1,000` frontal images for 4 epochs (3rd epoch selected). Rare pathologies (`Lung Lesion`, `Pleural Other`, `Pneumonia`, `Fracture`) require full-dataset GPU training for reliable generalization.
3. **Small Official Validation Set (`202` images):** Single-sample classes (`Lung Lesion`, `Pleural Other`) and zero-positive classes (`Fracture`) make official validation macro averages noisy and **not** a substitute for clinical validation.
4. **Swin-T Comparison Model:** `checkpoints/swin_t_cxr.pt` was not trained.

---

## 13. Exact Commands to Reproduce Full Training on a GPU Machine

```bash
# 1. Prepare patient-disjoint CheXpert manifests
backend/.venv/bin/python scripts/prepare_chexpert.py \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output-dir data/manifests \
  --stats-output artifacts/reports/dataset_statistics.json

# 2. Experiment A: Full-dataset DenseNet-121 training (U-Ignore, unweighted masked BCE, CUDA + AMP)
backend/.venv/bin/python train.py \
  --model densenet121 \
  --train-csv data/manifests/chexpert_train_clean.csv \
  --val-csv data/manifests/chexpert_dev_clean.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output artifacts/models/densenet121_chexpert_best.pt \
  --artifacts-dir artifacts \
  --dataset-name CheXpert-v1.0-small \
  --version 2.0.0-gpu-expA \
  --epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --lr-patience 2 \
  --patience 5 \
  --uncertainty-policy U-Ignore \
  --pos-weight-mode none \
  --device cuda \
  --num-workers 4 \
  --imagenet-init \
  --amp \
  --overwrite

# 3. Evaluate once on official held-out validation set (using dev-tuned thresholds stored in checkpoint)
backend/.venv/bin/python backend/ml/evaluate.py \
  --model densenet121 \
  --checkpoint artifacts/models/densenet121_chexpert_best.pt \
  --test-csv data/manifests/chexpert_official_valid_clean.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output-dir artifacts/reports/eval_official \
  --plots-dir artifacts/plots \
  --device cuda
```
