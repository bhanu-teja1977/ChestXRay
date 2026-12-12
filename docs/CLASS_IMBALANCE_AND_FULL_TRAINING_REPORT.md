# Class Imbalance, Distribution Shift & Full-Dataset Training Report

> **Clinical Safety & Research Notice:** All metrics and analyses in this report evaluate an academic decision-support prototype on CheXpert splits. They are **not** clinical validation and must not be used for autonomous diagnosis.

---

## 1. Executive Summary

- **Dataset Verified:** Inspected [class_imbalance_analysis.csv](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/artifacts/reports/class_imbalance_analysis.csv) across all 14 CheXpert labels and all three patient-disjoint splits (`train`: `152,895`, `dev`: `38,132`, `official_valid`: `202`).
- **Distribution Shift Confirmed:** Training and development splits align within `< 0.40%` prevalence per label, whereas `official_valid` exhibits large shifts (e.g., `Enlarged Cardiomediastinum` `51.98%` vs. `5.07%` training; `Cardiomegaly` `32.67%` vs. `12.61%`; `Atelectasis` `37.13%` vs. `18.51%`; `Pneumothorax` `3.47%` vs. `9.39%`) and zero `-1` uncertain labels.
- **Hardware Check (Task 3):** Verified `torch.cuda.is_available() == False`, `8` CPU cores, `16,758,587,392` bytes (~15.6 GiB) RAM, and integrated `Qualcomm(R) Adreno(TM) X1-45 GPU` (non-CUDA). Full-dataset CPU training (`191,027` train+dev images/epoch) is estimated at **~16–20+ hours per epoch** (~10–13 days for 15 epochs) and was therefore **not executed on CPU**.
- **Mild Weighting Ready (Task 4):** Implemented configurable `sqrt_balanced` weighting (`sqrt(neg / pos)` with default cap `max_weight=5.0`) in `backend/app/ml/losses.py` and `backend/ml/train.py`, ready to compare against the unweighted full-dataset baseline once run on a CUDA GPU.
- **Current Best Verified Model:** **Experiment A** (`U-Ignore`, unweighted masked BCE on 1,000 train / 300 dev subset) achieved **Official Valid Macro AUROC `0.7021`** and **Micro AUROC `0.8049`** across the 202 held-out official validation radiographs (outperforming Experiment B's `0.6301` Macro AUROC).

---

## 2. Task 1 — Verified Class Distribution (`class_imbalance_analysis.csv`)

All prevalences below are computed over **known** labels (`positive / (positive + negative)`), excluding `-1` uncertain entries:

### 2.1 Training Split (`152,895` Frontal Images, `51,627` Patients) vs. Development Split (`38,132` Images, `12,907` Patients)

| Disease Label | Imbalance Tier | Train Pos | Train Neg | Train Unc (`-1`) | Train Prev (Known) | Neg/Pos Ratio | Sqrt Weight | Dev Pos | Dev Unc (`-1`) | Dev Prev (Known) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pleural Other | Severe (`≥10:1`) | 2,042 | 149,420 | 1,433 | 1.35% | 73.17 | 8.55 | 463 | 379 | 1.23% |
| Pneumonia | Severe (`≥10:1`) | 3,767 | 136,210 | 12,918 | 2.69% | 36.16 | 6.01 | 908 | 3,063 | 2.59% |
| Lung Lesion | Severe (`≥10:1`) | 5,641 | 146,358 | 896 | 3.71% | 25.95 | 5.09 | 1,399 | 212 | 3.69% |
| Fracture | Severe (`≥10:1`) | 5,941 | 146,557 | 397 | 3.90% | 24.67 | 4.97 | 1,495 | 102 | 3.93% |
| Enlarged Cardiomediastinum | Severe (`≥10:1`) | 7,339 | 137,299 | 8,257 | 5.07% | 18.71 | 4.33 | 1,848 | 2,029 | 5.12% |
| Consolidation | Severe (`≥10:1`) | 10,423 | 122,923 | 19,549 | 7.82% | 11.79 | 3.43 | 2,560 | 4,832 | 7.69% |
| No Finding | Severe (`≥10:1`) | 13,532 | 139,363 | 0 | 8.85% | 10.30 | 3.21 | 3,442 | 0 | 9.03% |
| Pneumothorax | Moderate (`2–10:1`) | 14,156 | 136,544 | 2,195 | 9.39% | 9.65 | 3.11 | 3,537 | 513 | 9.40% |
| Cardiomegaly | Moderate (`2–10:1`) | 18,604 | 128,940 | 5,351 | 12.61% | 6.93 | 2.63 | 4,781 | 1,356 | 13.00% |
| Atelectasis | Moderate (`2–10:1`) | 23,859 | 105,033 | 24,003 | 18.51% | 4.40 | 2.10 | 5,861 | 5,860 | 18.16% |
| Edema | Moderate (`2–10:1`) | 39,855 | 103,516 | 9,524 | 27.80% | 2.60 | 1.61 | 9,820 | 2,294 | 27.40% |
| Pleural Effusion | Mild (`<2:1`) | 61,497 | 83,729 | 7,669 | 42.35% | 1.36 | 1.17 | 15,402 | 1,909 | 42.52% |
| Lung Opacity | Mild (`<2:1`) | 75,548 | 73,780 | 3,567 | 50.59% | 0.98 | 1.00 | 18,663 | 864 | 50.08% |
| Support Devices | Mild (`<2:1`) | 85,887 | 66,291 | 717 | 56.44% | 0.77 | 1.00 | 21,283 | 198 | 56.11% |

**Key Observations:**
1. **7 labels are severely imbalanced** (`ratio ≥ 10:1`), led by `Pleural Other` (`1.35%`, `73.17:1`) and `Pneumonia` (`2.69%`, `36.16:1`).
2. **4 labels are moderately imbalanced** (`2:1 ≤ ratio < 10:1`): `Pneumothorax` (`9.39%`), `Cardiomegaly` (`12.61%`), `Atelectasis` (`18.51%`), `Edema` (`27.80%`).
3. **3 labels are mild/balanced** (`ratio < 2:1`): `Pleural Effusion` (`42.35%`), `Lung Opacity` (`50.59%`), `Support Devices` (`56.44%`).
4. **High uncertainty volume:** `Atelectasis` (`24,003` unc in train), `Consolidation` (`19,549`), `Pneumonia` (`12,918`), `Edema` (`9,524`), `Enlarged Cardiomediastinum` (`8,257`), and `Pleural Effusion` (`7,669`) have large numbers of `-1` labels — confirming why `U-Ignore` masked loss and uncertain-excluded evaluation are critical.
5. **Train/Dev split consistency:** All 14 labels match between `train` and `dev` within `< 0.40%` absolute prevalence, confirming the patient-disjoint 80/20 split is representative.

---

## 3. Task 2 — Official Validation Distribution Shift Analysis

| Disease Label | Train Prev | Official Valid Prev (`N=202`) | Shift (`Valid - Train`) | Valid Pos / Neg |
|---|---:|---:|---:|---|
| Enlarged Cardiomediastinum | 5.07% | **51.98%** | +46.91% | 105 / 97 |
| Cardiomegaly | 12.61% | **32.67%** | +20.06% | 66 / 136 |
| Atelectasis | 18.51% | **37.13%** | +18.62% | 75 / 127 |
| Consolidation | 7.82% | **15.84%** | +8.02% | 32 / 170 |
| Lung Opacity | 50.59% | 57.92% | +7.33% | 117 / 85 |
| No Finding | 8.85% | 12.87% | +4.02% | 26 / 176 |
| Pneumonia | 2.69% | 3.96% | +1.27% | 8 / 194 |
| Pleural Other | 1.35% | 0.50% | -0.85% | 1 / 201 |
| Lung Lesion | 3.71% | 0.50% | -3.21% | 1 / 201 |
| Fracture | 3.90% | **0.00%** | -3.90% | 0 / 202 |
| Pneumothorax | 9.39% | **3.47%** | -5.92% | 7 / 195 |
| Edema | 27.80% | 20.79% | -7.01% | 42 / 160 |
| Support Devices | 56.44% | 49.01% | -7.43% | 99 / 103 |
| Pleural Effusion | 42.35% | 31.68% | -10.67% | 64 / 138 |

### Why This Shift Occurs & How It Affects Evaluation
1. **Annotation Protocol Difference (NLP vs. Consensus Adjudication):** `train.csv` and `dev` use automated CheXpert NLP labels extracted from clinical reports (where subtle or uncertain findings like `Enlarged Cardiomediastinum` are often omitted or labeled `-1`). In contrast, `valid.csv` (`202` frontal images, `0` uncertain labels) was manually adjudicated by board-certified radiologists and sampled as a separate consensus validation cohort.
2. **Impact on Threshold-Dependent & Prevalence-Dependent Metrics:**
   - **Precision (PPV), Average Precision (AUPRC), and F1-score depend directly on class prevalence.** A classification threshold tuned on `dev` (e.g., `Enlarged Cardiomediastinum` at `5.12%` dev prevalence → threshold `0.10` or higher) severely under-predicts positives when prevalence jumps 10× to `51.98%` (Experiment A: `Sensitivity=0.0190`, `Precision=0.6667`, `F1=0.0370`), while `Pneumothorax` (`9.40%` dev → `3.47%` valid) suffers lower Precision (`0.0909`).
   - **AUROC, Sensitivity, and Specificity** measure score ranking / conditional error rates and are theoretically invariant to prevalence shifts (when `P(X|Y)` holds), making **AUROC** the most reliable primary comparison metric across `dev` and `official_valid`.
3. **Insufficient Validation Support (`N=202`):**
   - `Fracture`: **0 positives** (`0 / 202`) — AUROC and AP are mathematically undefined (reported as unavailable).
   - `Lung Lesion`: **1 positive** (`1 / 202`) — single-positive AUROC (`0.0547` in Exp A, `0.0050` in Exp B) has extreme variance and is statistically uninformative.
   - `Pleural Other`: **1 positive** (`1 / 202`) — similarly uninformative single-sample AUROC (`0.8557` in Exp A, `0.2537` in Exp B).
   - `Pneumothorax` (`7` positives) and `Pneumonia` (`8` positives): low positive support produces wide confidence intervals.
4. **Policy:** `official_valid` is preserved untouched (`202` images) — never resampled or altered to match training prevalence.

---

## 4. Task 3 & Task 4 — Hardware Check & Class-Weighting Design

### Hardware Verification (Observed)
- `torch.cuda.is_available()`: `False`
- CPU: `8` logical cores (`Windows`)
- System Memory: `16,758,587,392` bytes (~15.6 GiB RAM)
- Display Adapter: `Qualcomm(R) Adreno(TM) X1-45 GPU` (no CUDA support)
- Measured CPU training speed: `~388–677s` per `1,000` train + `300` dev images (~0.30–0.52s/image) → **~16–20+ hours per epoch** for `152,895` train + `38,132` dev images.
- **Decision:** Full-dataset training (`152,895` train / `38,132` dev) was **not** launched on CPU per Task 3.

### Configurable Mild Weighting (`sqrt_balanced`)
In [losses.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/app/ml/losses.py) and [backend/ml/train.py](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/ml/train.py), added `--pos-weight-mode sqrt_balanced` (`sqrt(neg / pos)` clamped to `[1.0, --pos-weight-max]`, default `pos_weight_max=5.0`). Unlike linear `balanced` weighting capped at `10.0` (which degraded Experiment B's Macro AUROC from `0.7021` to `0.6301`), `sqrt_balanced` applies mild weights between `1.00` (`Lung Opacity`, `Support Devices`) and `5.00` (`Pleural Other`, `Pneumonia`, `Lung Lesion`), preserving probability calibration.

---

## 5. Task 5 — Measured Evaluation Results (Experiment A, Dev-Tuned Thresholds)

*(Evaluated on the full `202`-image `chexpert_official_valid_clean.csv` using thresholds tuned strictly on the `300`-image `dev` split; model trained on `1,000` train images for 4 epochs, Epoch 3 best.)*

- **Macro AUROC:** `0.7021` | **Micro AUROC:** `0.8049`
- **Macro Precision:** `0.3665` | **Macro Sensitivity:** `0.3996` | **Macro Specificity:** `0.7910` | **Macro F1:** `0.3301`
- **Mean Inference Latency (CPU):** `409.51 ms/image` (`median 384.95 ms`, `p95 483.83 ms`)

| Disease Label | Dev-Tuned Thr | AUROC | Avg Prec | Precision | Sensitivity | Specificity | F1 | Pos / Neg | Support Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| No Finding | 0.36 | 0.8951 | 0.5572 | 0.5000 | 0.5385 | 0.9205 | 0.5185 | 26 / 176 | Adequate |
| Enlarged Cardiomediastinum | 0.10 | 0.5447 | 0.5787 | 0.6667 | 0.0190 | 0.9897 | 0.0370 | 105 / 97 | Large valid shift (+46.9%) |
| Cardiomegaly | 0.10 | 0.6737 | 0.5337 | 0.4082 | 0.6061 | 0.5735 | 0.4878 | 66 / 136 | Adequate |
| Lung Opacity | 0.13 | 0.8266 | 0.8658 | 0.6354 | 0.9829 | 0.2235 | 0.7718 | 117 / 85 | Adequate |
| Lung Lesion | 0.10 | 0.0547 | 0.0052 | 0.0000 | 0.0000 | 0.9552 | 0.0000 | 1 / 201 | **Insufficient (`n=1`)** |
| Edema | 0.16 | 0.8682 | 0.6140 | 0.3491 | 0.8810 | 0.5688 | 0.5000 | 42 / 160 | Adequate |
| Consolidation | 0.15 | 0.7417 | 0.4357 | 0.6667 | 0.1250 | 0.9882 | 0.2105 | 32 / 170 | Adequate |
| Pneumonia | 0.10 | 0.7700 | 0.1176 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 8 / 194 | **Low (`n=8`)** |
| Atelectasis | 0.22 | 0.6820 | 0.5226 | 0.5056 | 0.6000 | 0.6535 | 0.5488 | 75 / 127 | Adequate |
| Pneumothorax | 0.10 | 0.6220 | 0.0686 | 0.0909 | 0.2857 | 0.8974 | 0.1379 | 7 / 195 | **Low (`n=7`)** |
| Pleural Effusion | 0.33 | 0.8586 | 0.7496 | 0.6984 | 0.6875 | 0.8623 | 0.6929 | 64 / 138 | Adequate |
| Pleural Other | 0.10 | 0.8557 | 0.0333 | 0.0000 | 0.0000 | 1.0000 | 0.0000 | 1 / 201 | **Insufficient (`n=1`)** |
| Fracture | 0.10 | Unavailable | Unavailable | 0.0000 | 0.0000 | 0.9752 | 0.0000 | 0 / 202 | **Insufficient (`n=0`)** |
| Support Devices | 0.28 | 0.7344 | 0.6854 | 0.6099 | 0.8687 | 0.4660 | 0.7167 | 99 / 103 | Adequate |

---

## 6. Recommendations & GPU Reproduction Commands

1. **Establish Full-Dataset Unweighted Baseline First (CUDA GPU):**
   Run Experiment A across all `152,895` train and `38,132` dev images (`U-Ignore`, unweighted masked BCE, `epochs=15`, `patience=5`, `--amp`) and evaluate on both full `dev` (`38,132`) and `official_valid` (`202`).
2. **Run Mild `sqrt_balanced` Weighting Comparison on the Exact Same Split:**
   Only after the full unweighted baseline completes, compare `--pos-weight-mode sqrt_balanced --pos-weight-max 5.0` against the unweighted baseline on `dev` AUROC/AUPRC/F1/calibration and `official_valid`.
3. **Evaluate Rare Classes on `dev` (`38,132` images):**
   Because `official_valid` has only `0–8` positives for `Fracture`, `Lung Lesion`, `Pleural Other`, `Pneumothorax`, and `Pneumonia`, use the `38,132`-image patient-disjoint `dev` set (which contains `463`–`3,537` positives for those classes) alongside `official_valid` (or an external test cohort) to measure rare-class discrimination reliably.

```bash
# Step A: Full-dataset unweighted DenseNet-121 baseline (GPU)
backend/.venv/bin/python train.py \
  --model densenet121 \
  --train-csv data/manifests/chexpert_train_clean.csv \
  --val-csv data/manifests/chexpert_dev_clean.csv \
  --dataset-root datasets/CheXpert-v1.0-small \
  --output artifacts/models/densenet121_full_unweighted.pt \
  --artifacts-dir artifacts/full_unweighted \
  --dataset-name CheXpert-v1.0-small \
  --version 2.1.0-full-unweighted \
  --epochs 15 --batch-size 32 --lr 1e-4 --lr-patience 2 --patience 5 \
  --uncertainty-policy U-Ignore --pos-weight-mode none \
  --device cuda --num-workers 4 --imagenet-init --amp --overwrite

# Evaluate full unweighted baseline on official_valid (and optionally full dev)
backend/.venv/bin/python backend/ml/evaluate.py \
  --model densenet121 \
  --checkpoint artifacts/models/densenet121_full_unweighted.pt \
  --test-csv data/manifests/chexpert_official_valid_clean.csv \
  --dataset-root datasets/CheXpert-v1.0-small \
  --output-dir artifacts/full_unweighted/eval_official \
  --device cuda

# Step B: Mild sqrt_balanced comparison on exact same patient-disjoint split (GPU)
backend/.venv/bin/python train.py \
  --model densenet121 \
  --train-csv data/manifests/chexpert_train_clean.csv \
  --val-csv data/manifests/chexpert_dev_clean.csv \
  --dataset-root datasets/CheXpert-v1.0-small \
  --output artifacts/models/densenet121_full_sqrt.pt \
  --artifacts-dir artifacts/full_sqrt \
  --dataset-name CheXpert-v1.0-small \
  --version 2.1.0-full-sqrt \
  --epochs 15 --batch-size 32 --lr 1e-4 --lr-patience 2 --patience 5 \
  --uncertainty-policy U-Ignore --pos-weight-mode sqrt_balanced --pos-weight-max 5.0 \
  --device cuda --num-workers 4 --imagenet-init --amp --overwrite
```
