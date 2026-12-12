# CheXpert DenseNet-121 Training & Evaluation Report

> **Research vs. Clinical Validation Notice:** Metrics below are **research evaluation metrics** computed on a small CPU-trained subset (`1,000` train / `300` dev) and evaluated on the small CheXpert official validation split (`202` frontal images). They do **not** represent clinical-grade validation or regulatory readiness.

## 1. Selected Model & Checkpoint
- **Selected Experiment:** Experiment A (`U-Ignore`, unweighted masked BCE)
- **Saved Model:** `artifacts/models/densenet121_chexpert_best.pt` (also deployed to `checkpoints/densenet121_cxr.pt`)
- **Architecture:** `DenseNet121CXR` (`densenet121`, ImageNet-initialized, 14 CheXpert outputs)
- **Preprocessing:** Aspect-ratio-preserving `ResizeWithPad(224x224)` + RGB + ImageNet normalization (`mean=(0.485, 0.456, 0.406)`, `std=(0.229, 0.224, 0.225)`), horizontal flip disabled by default.

## 2. Experiment Comparison (Official Validation Split, 202 Frontal Images)

| Experiment | Uncertainty Policy | Weighting | Train / Dev Samples | Best Dev Loss | Dev Macro AUROC | Official Macro AUROC | Official Micro AUROC | Official Macro F1 | Official Macro Specificity | Duration (s) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline (prior run) | `u-mixed` (pre-baked) | None | 1500 / N/A (tuned on `valid.csv`) | 0.4189 | — | 0.6680 | — | 0.4280 | 0.7158 | — |
| Experiment A | `U-Ignore` (masked BCE) | None | 1000 / 300 | 0.3211 | 0.7233 | **0.7021** | **0.8049** | 0.3301 | **0.7910** | 1956.1 |
| Experiment B | `U-Ignore` (masked BCE) | Balanced (`max=10.0`) | 1000 / 300 | 0.8020 | 0.7084 | 0.6301 | 0.7728 | 0.3311 | 0.7399 | 2012.5 |

**Selection Rationale:** Experiment A outperformed Experiment B on held-out Macro AUROC (`0.7021` vs `0.6301`), Micro AUROC (`0.8049` vs `0.7728`), Precision (`0.3665` vs `0.3034`), and Specificity (`0.7910` vs `0.7399`), with cleaner probability calibration.

## 3. Experiment A Per-Label Metrics (Official Validation Split, Dev-Tuned Thresholds)

| Disease Label | Threshold | AUROC | Avg Precision | Precision | Sensitivity | Specificity | F1 | TP / FP / TN / FN | Pos / Neg / Unc |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| No Finding | 0.36 | 0.8951 | 0.5572 | 0.5000 | 0.5385 | 0.9205 | 0.5185 | 14 / 14 / 162 / 12 | 26 / 176 / 0 |
| Enlarged Cardiomediastinum | 0.10 | 0.5447 | 0.5787 | 0.6667 | 0.0190 | 0.9897 | 0.0370 | 2 / 1 / 96 / 103 | 105 / 97 / 0 |
| Cardiomegaly | 0.10 | 0.6737 | 0.5337 | 0.4082 | 0.6061 | 0.5735 | 0.4878 | 40 / 58 / 78 / 26 | 66 / 136 / 0 |
| Lung Opacity | 0.13 | 0.8266 | 0.8658 | 0.6354 | 0.9829 | 0.2235 | 0.7718 | 115 / 66 / 19 / 2 | 117 / 85 / 0 |
| Lung Lesion | 0.10 | 0.0547 | 0.0052 | 0.0000 | 0.0000 | 0.9552 | 0.0000 | 0 / 9 / 192 / 1 | 1 / 201 / 0 |
| Edema | 0.16 | 0.8682 | 0.6140 | 0.3491 | 0.8810 | 0.5688 | 0.5000 | 37 / 69 / 91 / 5 | 42 / 160 / 0 |
| Consolidation | 0.15 | 0.7417 | 0.4357 | 0.6667 | 0.1250 | 0.9882 | 0.2105 | 4 / 2 / 168 / 28 | 32 / 170 / 0 |
| Pneumonia | 0.10 | 0.7700 | 0.1176 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0 / 0 / 194 / 8 | 8 / 194 / 0 |
| Atelectasis | 0.22 | 0.6820 | 0.5226 | 0.5056 | 0.6000 | 0.6535 | 0.5488 | 45 / 44 / 83 / 30 | 75 / 127 / 0 |
| Pneumothorax | 0.10 | 0.6220 | 0.0686 | 0.0909 | 0.2857 | 0.8974 | 0.1379 | 2 / 20 / 175 / 5 | 7 / 195 / 0 |
| Pleural Effusion | 0.33 | 0.8586 | 0.7496 | 0.6984 | 0.6875 | 0.8623 | 0.6929 | 44 / 19 / 119 / 20 | 64 / 138 / 0 |
| Pleural Other | 0.10 | 0.8557 | 0.0333 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 0 / 0 / 201 / 1 | 1 / 201 / 0 |
| Fracture | 0.10 | Unavailable | Unavailable | 0.0000 | 0.0000 | 0.9752 | 0.0000 | 0 / 5 / 197 / 0 | 0 / 202 / 0 |
| Support Devices | 0.28 | 0.7344 | 0.6854 | 0.6099 | 0.8687 | 0.4660 | 0.7167 | 86 / 55 / 48 / 13 | 99 / 103 / 0 |

*(Note: `Fracture` has 0 positives in the 202-image official validation set so AUROC is undefined/unavailable; `Lung Lesion` and `Pleural Other` have only 1 positive sample each.)*
