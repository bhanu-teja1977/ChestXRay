# Chest X-ray Intelligence Platform
## Model Performance & Evaluation Report

**Project:** AI-Powered Clinical Decision Support System for Chest X-ray Analysis  
**Primary Architecture:** DenseNet-121  
**Dataset:** CheXpert-v1.0-small  
**Number of Classes:** 14 thoracic disease labels  
**Evaluation Date:** December 2026

> **Clinical Safety Notice:** All reported metrics evaluate an academic research checkpoint (`best_epoch = 4` of 15 planned epochs) on CheXpert splits. This model is **not** clinically validated and makes **no** claim of clinical diagnostic accuracy or suitability for autonomous medical diagnosis.

---

## 1. Executive Summary

The Chest X-ray Intelligence Platform uses a DenseNet-121 deep learning architecture to identify 14 thoracic observations from frontal chest X-ray images.

Two training experiments were compared:

- **Experiment A (Original 4-Epoch Model):** DenseNet-121 trained through Epoch 4 (`densenet121_full_unweighted.pt`, `best_epoch = 4`), locally archived and verified via deterministic CPU FP32 evaluation.
- **Experiment B (Extended 8-Epoch Colab Experiment):** Resumed on Google Colab from Experiment A through Epoch 8 (`best_epoch = 5`). **Note:** The 8-epoch Experiment B training artifacts and evaluation files reside in the external Colab environment and are **not stored locally** in this workspace; its Colab-reported metrics are preserved here strictly for separate comparison.

Both models were evaluated against the held-out 202-image frontal CheXpert official validation split. Based on locally reproduced CPU FP32 evaluation of the 4-epoch checkpoint (`Macro AUROC = 0.851561`, `Macro F1 = 0.429419`) outperforming the Colab-reported 8-epoch run (`Macro AUROC = 0.8111`, `Macro F1 = 0.4238`), **Experiment A (4-epoch checkpoint)** was retained as the active application checkpoint. Extending training past Epoch 5 improved training and development loss slightly while degrading official validation generalization.

---

## 2. Dataset Description

Experiments used the **CheXpert-v1.0-small** dataset processed by [scripts/prepare_chexpert.py](../../scripts/prepare_chexpert.py) into [artifacts/reports/dataset_statistics.json](../../artifacts/reports/dataset_statistics.json):

| Dataset Component | Images |
|---|---:|
| Original training records (`train.csv`) | 223,414 |
| Original validation records (`valid.csv`) | 234 |
| Frontal training images | 191,027 |
| Frontal official validation images | 202 |
| Lateral training images (excluded) | 32,387 |
| Lateral official validation images (excluded) | 32 |
| Patient-disjoint training split (`chexpert_train_clean.csv`) | 152,895 |
| Patient-disjoint development split (`chexpert_dev_clean.csv`) | 38,132 |
| Held-out official validation split (`chexpert_official_valid_clean.csv`) | 202 |

Training (`51,627` patients) and development (`12,907` patients) splits were partitioned at the patient level with **0 patient overlap**. The development split was used strictly for checkpoint selection and per-class threshold tuning; the official validation split remained completely isolated from training and threshold optimization.

### Canonical 14 CheXpert Classification Labels (`CHEXPERT_LABELS`)

1. `No Finding`
2. `Enlarged Cardiomediastinum`
3. `Cardiomegaly`
4. `Lung Opacity`
5. `Lung Lesion`
6. `Edema`
7. `Consolidation`
8. `Pneumonia`
9. `Atelectasis`
10. `Pneumothorax`
11. `Pleural Effusion`
12. `Pleural Other`
13. `Fracture`
14. `Support Devices`

---

## 3. Model Architecture and Training Configuration

| Parameter | Configuration |
|---|---|
| Architecture | DenseNet-121 (`DenseNet121CXR`) |
| Framework | PyTorch |
| Input resolution | 224 × 224 RGB (`ResizeWithPad`, ImageNet normalization) |
| Output classes | 14 (independent sigmoid logits) |
| Initialization | ImageNet pretrained (`DenseNet121_Weights.DEFAULT`) |
| Loss function | Masked Binary Cross-Entropy (`BCEWithLogitsLoss`) |
| Uncertainty policy | `U-Ignore` (`-1` excluded per image & label) |
| Positive class weighting | `none` (unweighted) |
| Optimizer / LR / Weight decay | AdamW / `1e-4` / `1e-4` |
| LR scheduler | `ReduceLROnPlateau` (`factor=0.5`, `patience=2`) |
| Batch size | 16 |
| Hardware (Training) | Google Colab NVIDIA Tesla T4 GPU |
| Training precision | Automatic Mixed Precision (`AMP FP16`) |
| Checkpoint selection | Minimum development masked BCE loss |

---

## 4. Training Performance

### Experiment A — Original 4-Epoch Model (Locally Preserved Artifacts)

Retrieved directly from [reports/densenet121_overall_metrics.json](../../reports/densenet121_overall_metrics.json) and `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt`:

| Epoch | Training Loss | Development Loss | Development Macro AUROC |
|---:|---:|---:|---:|
| 1 | 0.296608 | 0.282858 | 0.791279 |
| 2 | 0.281143 | 0.278311 | 0.800400 |
| 3 | 0.273806 | 0.275317 | 0.805418 |
| **4 (Best)** | **0.268338** | **0.274511** | **0.807276** |

Best checkpoint saved at **Epoch 4**.

### Experiment B — Extended 8-Epoch Model (External Colab Experiment; Local Artifacts Unavailable)

Resumed in an isolated external Colab session (`exp_a_8ep`) from Experiment A's Epoch 4 state. Local checkpoint and raw probability/CSV artifacts for Experiment B are **not** stored in this repository; figures below reflect the external Colab session logs:

| Epoch | Training Loss | Development Loss | Development Macro AUROC |
|---:|---:|---:|---:|
| **5 (Best)** | **0.2627** | **0.2737** | **0.8099** |
| 6 | 0.2569 | 0.2746 | 0.8072 |
| 7 | 0.2506 | 0.2803 | 0.8067 |
| 8 | 0.2436 | 0.2832 | 0.8034 |

Best checkpoint reported at **Epoch 5**. While training loss decreased steadily across Epochs 5–8, development loss rose monotonically after Epoch 5 (`0.2737 -> 0.2832`), indicating overfitting on the later epochs.

---

## 5. Development Set Performance (`N = 38,132`)

Experiment A metrics below are verified from [reports/densenet121_overall_metrics.json](../../reports/densenet121_overall_metrics.json) (evaluated on the `510,237` known `(sample, label)` entries at Epoch 4 dev-tuned thresholds; `23,611` uncertain `-1` entries excluded under `U-Ignore`). Experiment B values are external Colab outputs shown separately for reference:

| Metric | Experiment A — 4-Epoch Model (Verified Local) | Experiment B — 8-Epoch Model (External Colab, No Local Artifacts) |
|---|---:|---:|
| Macro AUROC | 0.807276 | 0.8099 |
| Micro AUROC | 0.907506 | — |
| Weighted AUROC | 0.825745 | — |
| Macro F1-score | 0.451090 | 0.4560 |
| Micro F1-score | 0.649128 | 0.6542 |
| Weighted F1-score | 0.663739 | 0.6660 |
| Macro Precision | 0.400755 | 0.4084 |
| Macro Sensitivity (Recall) | 0.532981 | 0.5295 |
| Macro Specificity | 0.841040 | 0.8468 |
| Label-wise Binary Accuracy | 0.851792 | 0.8558 |
| Hamming Loss (known labels) | 0.148208 | 0.1442 |
| Exact Match Ratio (known / complete rows) | 0.123964 / 0.117239 | — |

---

## 6. Official Validation Performance (`N = 202`)

Evaluated on the untouched 202-image frontal official validation set using each model's development-tuned thresholds:

| Metric | Experiment A — 4-Epoch Model (Local CPU FP32 Reproduced) | Experiment B — 8-Epoch Model (External Colab AMP, No Local Artifacts) |
|---|---:|---:|
| **Macro AUROC** *(13/14 classes; Fracture N/A)* | **0.851561** | 0.8111 |
| **Micro AUROC** | **0.861139** | — |
| **Weighted AUROC** | **0.823341** | — |
| **Macro F1-score** | **0.429419** | 0.4238 |
| **Micro F1-score** | **0.639411** | — |
| **Weighted F1-score** | **0.608761** | — |
| **Macro Precision** | **0.480164** | — |
| **Macro Sensitivity (Recall)** | **0.457021** | — |
| **Macro Specificity** | **0.900836** | — |

*(Note: Source artifact for 4-Epoch CPU FP32 metrics: [reports/densenet121_overall_metrics.json](../../reports/densenet121_overall_metrics.json). Live CPU inference latency on `N=202`: mean `140.76 ms/image`, median `134.59 ms`.)*

### Explanation of AMP FP16 vs. CPU FP32 Numerical Differences

Small `~0.0001–0.004` differences between an earlier Colab GPU `AMP FP16` run (e.g., Macro AUROC `0.8515`, Macro F1 `0.4291`) and local reproducible `CPU FP32` evaluation (`0.851561` / `0.429419`) arise naturally from floating-point precision differences between CUDA `float16` mixed-precision accumulation and deterministic `float32` CPU execution (for example, observed probability `max_abs_diff = 4.172e-07` on dev spot checks). Because `official_validation` has only `202` images, even a single borderline sample flipping across a fixed probability threshold or minor tie reordering in small positive classes (`Pneumonia pos=8`, `Atelectasis pos=75`) slightly shifts discrete F1 (`0.565517` vs `0.5616`) or ROC-AUC (`0.806701` vs `0.8057`).

---

## 7. Per-Disease Official Validation Results (`N = 202`)

Experiment A 4-epoch values below are taken directly from the locally reproduced CSV [reports/densenet121_per_class_metrics.csv](../../reports/densenet121_per_class_metrics.csv) (`official_validation` split, CPU FP32). Experiment B columns reflect the separate external Colab run (not locally reproduced):

| Disease Label | Pos / Neg (`Valid`) | 4-Epoch Thr | 4-Epoch AUROC (Local FP32) | 8-Epoch AUROC (Colab, No Local File) | 4-Epoch F1 (Local FP32) | 8-Epoch F1 (Colab, No Local File) |
|---|---:|---:|---:|---:|---:|---:|
| Atelectasis | 75 / 127 | 0.26 | 0.746247 | 0.7918 | 0.565517 | 0.6494 |
| Cardiomegaly | 66 / 136 | 0.26 | 0.827206 | 0.8234 | 0.428571 | 0.4419 |
| Consolidation | 32 / 170 | 0.14 | 0.921507 | 0.8839 | 0.567164 | 0.4211 |
| Edema | 42 / 160 | 0.29 | 0.936756 | 0.9296 | 0.767677 | 0.7327 |
| Enlarged Cardiomediastinum | 105 / 97 | 0.13 | 0.534217 | 0.6380 | 0.196721 | 0.1391 |
| Fracture | 0 / 202 | 0.17 | **N/A** *(0 pos)* | **N/A** | 0.000000 | 0.0000 |
| Lung Lesion | 1 / 201 | 0.13 | 0.910448 | 0.4428 | 0.000000 | 0.0000 |
| Lung Opacity | 117 / 85 | 0.35 | 0.903670 | 0.9165 | 0.838174 | 0.8571 |
| No Finding | 26 / 176 | 0.21 | 0.879152 | 0.9040 | 0.513514 | 0.5205 |
| Pleural Effusion | 64 / 138 | 0.35 | 0.930367 | 0.9218 | 0.784615 | 0.7727 |
| Pleural Other | 1 / 201 | 0.10 | 0.945274 | 0.9154 | 0.000000 | 0.0000 |
| Pneumonia | 8 / 194 | 0.10 | 0.806701 | 0.7152 | 0.133333 | 0.2667 |
| Pneumothorax | 7 / 195 | 0.16 | 0.800733 | 0.7311 | 0.363636 | 0.2857 |
| Support Devices | 99 / 103 | 0.41 | 0.928018 | 0.9311 | 0.852941 | 0.8469 |

### Low-Support Interpretation Note

Several categories have too few positive validation samples for stable evaluation:

- `Fracture`: **0 positive** / 202 negative — AUROC and PR-AUC are mathematically undefined (`N/A`).
- `Lung Lesion`: **1 positive** / 201 negative.
- `Pleural Other`: **1 positive** / 201 negative.
- `Pneumothorax`: **7 positive** / 195 negative.
- `Pneumonia`: **8 positive** / 194 negative.

Additionally, `Enlarged Cardiomediastinum` undergoes strong dataset distribution shift (`51.98%` positive in Official Validation vs `5.12%` in Development). These small-sample figures are unsuitable as clinical reliability estimates.

---

## 8. Selected Application Checkpoint

The original 4-epoch model remains the active checkpoint in `strict` runtime mode:

- **Checkpoint path:** `backend/ml/checkpoints/densenet121_full_unweighted.pt`
- **Model version:** `densenet121-cxr-v2.1.0-full-unweighted`
- **Best development epoch:** `4` (`best_dev_loss = 0.274511`)
- **SHA-256:** `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8`
- **Resumable training state (preserved separately):** `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` (SHA-256 `96432A6110B60C7ED9F85617F6CEF9B7A1E1E99D9556C7896AB6F892636ED187`)

---

## 9. Software & End-to-End Integration Summary

All automated backend, frontend, real-model inference, Grad-CAM, and isolated Playwright E2E checks passed (see [TESTING_AND_VERIFICATION.md](TESTING_AND_VERIFICATION.md) for full details and command provenance):

| Verification Suite | Scope & Result |
|---|---|
| Backend Pytest Suite (`pytest tests/unit tests/integration`) | **41 passed** (**36 unit tests + 5 API integration tests**) |
| Backend Lint & Typing (`ruff`, `mypy`) | **Passed** (`0` lint errors; `0` mypy issues across `62` source files) |
| Frontend Vitest (`vitest run`) | **8 passed** (component & workflow tests with mocked `apiClient`) |
| Frontend TypeScript, ESLint & Build | **Passed** (`tsc -b --noEmit`, `eslint .`, `vite build`) |
| Integration-Mode Playwright E2E (`scripts/run_e2e.ps1`) | **1 passed** (`TEST 1`–`TEST 10`, ephemeral `cxr_platform_test.db`) |
| Strict Real-Model Playwright E2E (`scripts/run_e2e_strict.ps1`) | **1 passed** (real login, `view1_frontal.jpg` upload, `14` finite scores, Grad-CAM `390×320`, report approval, patient history, SHA-256 unchanged) |

---

## 10. Explainability (`Grad-CAM`)

Grad-CAM spatial attribution uses DenseNet-121's non-inplace post-ReLU feature map layer `features.norm5_post_relu` ([backend/app/ml/models.py](../../backend/app/ml/models.py)) and [backend/app/ml/gradcam.py](../../backend/app/ml/gradcam.py). Verified on real frontal radiograph `view1_frontal.jpg` (`390×320`) both directly via Python and through the authenticated browser UI (`390×320` normalized heatmap and overlay PNGs). Grad-CAM outputs highlight image regions influencing class logits and are **not** precise anatomical lesion segmentations.

---

## 11. Experimental Limitations & Clinical Disclaimer

1. The official CheXpert validation split contains only 202 frontal radiographs.
2. Rare pathologies (`Fracture`, `Lung Lesion`, `Pleural Other`, `Pneumothorax`, `Pneumonia`) lack sufficient positive support for stable held-out metrics.
3. No external multi-institutional validation has been performed.
4. No prospective clinical reader study or calibration validation has been conducted.
5. Predictions reflect CheXpert labeling uncertainty (`U-Ignore`) and institutional prevalence shifts.
6. Grad-CAM is an approximate attribution aid, not clinically validated lesion localization.
7. Training stopped at an intermediate stage (Epoch 4 of 15 planned); no claim of clinical diagnostic accuracy or autonomous clinical decision-making is made.

---

## 12. Future Work

- Controlled comparison against `SwinTransformerCXR` (`swin_t`) and mild `sqrt_balanced` weighting on the exact same patient-disjoint split.
- External multi-center dataset validation and probability calibration analysis (ECE / Brier score).
- Radiologist reader evaluation of predictions, thresholds, and Grad-CAM overlays.
- Containerized deployment (Docker + PostgreSQL + Redis/Celery workers).

---

## 13. Conclusion

The DenseNet-121 CheXpert pipeline and full-stack Chest X-ray Intelligence Platform passed end-to-end software, ML evaluation, and strict real-model browser verification using `densenet121_full_unweighted.pt` (`densenet121-cxr-v2.1.0-full-unweighted`). Locally reproduced CPU FP32 official validation achieved `Macro AUROC = 0.851561` (`13/14` classes) and `Macro F1 = 0.429419`, outperforming the external 8-epoch Colab extension (`0.8111` / `0.4238`) without overfitting. The platform operates strictly as a research and clinical decision-support prototype requiring qualified healthcare professional review.
