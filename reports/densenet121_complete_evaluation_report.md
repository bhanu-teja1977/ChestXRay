# DenseNet-121 Complete Performance Evaluation Report

> **Intermediate Research Checkpoint Notice:** The evaluated checkpoint ([densenet121_full_unweighted.pt](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/backend/ml/checkpoints/densenet121_full_unweighted.pt)) was saved during an interrupted 15-epoch Google Colab Tesla T4 training run (`U-Ignore`, unweighted masked BCE). While the prompt initially noted Epoch 2 progress (`0.2811` / `0.2783` / `0.8004` / `0.3283`), inspecting the saved checkpoint artifacts shows training actually progressed through **Epoch 4** (`best_epoch = 4`, `best_dev_loss = 0.274511`). This remains an **intermediate research checkpoint** and is **not** a fully trained or clinically validated diagnostic system.

---

## 1. Checkpoint & Evaluation Provenance

| Attribute | Value |
|---|---|
| **Evaluated Checkpoint** | `backend/ml/checkpoints/densenet121_full_unweighted.pt` |
| **Checkpoint SHA-256** | `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8` |
| **Resume State Artifact** | `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` |
| **Resume SHA-256** | `96432A6110B60C7ED9F85617F6CEF9B7A1E1E99D9556C7896AB6F892636ED187` |
| **Architecture / Version** | `densenet121` / `densenet121-cxr-v2.1.0-full-unweighted` |
| **Training Dataset & Policy** | `CheXpert-v1.0-small` · Frontal radiographs · `U-Ignore` · `pos_weight_mode=none` |
| **Input & Preprocessing** | `224 × 224` RGB (`ResizeWithPad`, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) |
| **Saved Checkpoint Epoch** | `best_epoch = 4` (out of `15` planned epochs; total runtime `7701.02s`) |
| **Dev Prediction Source** | Retrieved `best_dev_probs` & `best_dev_targets` (`38,132 × 14`) saved with `best_state` at Epoch 4, verified against live `.pt` inference (`max_abs_diff = 4.172e-07`), with extended metrics newly calculated |
| **Official Validation Source** | Newly calculated via live CPU forward pass of `backend/ml/checkpoints/densenet121_full_unweighted.pt` over `data/manifests/chexpert_official_valid_clean.csv` (`202` images, mean latency `140.76 ms/image`) using dev-tuned thresholds |

---

## 2. Training Progression (Epochs 1–4, Retrieved from `.resume.pt`)

| Epoch | Train Loss (`U-Ignore`) | Dev Loss (`U-Ignore`) | Dev Macro ROC-AUC | Dev Macro F1 (`@ 0.50`) | Learning Rate | Epoch Duration |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.296608 | 0.282858 | 0.791279 | 0.293687 | `1.0e-4` | 2033.64 s |
| 2 | 0.281143 | 0.278311 | 0.800400 | 0.328329 | `1.0e-4` | 1927.26 s |
| 3 | 0.273806 | 0.275317 | 0.805418 | 0.342952 | `1.0e-4` | 1854.01 s |
| **4 (Best)** | **0.268338** | **0.274511** | **0.807276** | 0.328177 *(0.451090 after dev tuning)* | `1.0e-4` | 1854.49 s |

Train split known labels per epoch: `2,044,054`; Dev split known labels per epoch: `510,237` (out of `533,848` cells; `23,611` uncertain `-1` cells excluded by `U-Ignore`).

---

## 3. Overall Multi-Label Performance Metrics

Thresholds were tuned strictly on the Development split (`[0.10, 0.90]` maximizing per-class F1 on known labels) and applied untouched to the Official Validation split.

| Metric | Development Split (`N = 38,132`, Tuned Thresholds) | Development Split (`N = 38,132`, Default `0.50`) | Official Validation (`N = 202`, Dev-Tuned Thresholds) | Official Validation (`N = 202`, Default `0.50`) |
|---|---:|---:|---:|---:|
| **Macro ROC-AUC** | **0.807276** *(14/14 classes)* | 0.807276 *(14/14)* | **0.851561** *(13/14 classes; Fracture N/A)* | 0.851561 *(13/14)* |
| **Micro ROC-AUC** | **0.907506** | 0.907506 | **0.861139** | 0.861139 |
| **Weighted ROC-AUC** *(pos-support weighted)* | **0.825745** | 0.825745 | **0.823341** *(13/14)* | 0.823341 *(13/14)* |
| **Macro Average Precision (PR-AUC)** | **0.425760** | 0.425760 | **0.557866** *(13/14)* | 0.557866 *(13/14)* |
| **Macro F1-score** | **0.451090** | 0.328177 | **0.429419** | 0.301361 |
| **Micro F1-score** | **0.649128** | 0.645361 | **0.639411** | 0.540881 |
| **Weighted F1-score** *(pos-support weighted)* | **0.663739** | 0.598386 | **0.608761** | 0.457848 |
| **Macro Precision** | **0.400755** | 0.571936 | **0.480164** | 0.502670 |
| **Macro Sensitivity (Recall)** | **0.532981** | 0.284610 | **0.457021** | 0.258934 |
| **Macro Specificity** | **0.841040** | 0.934863 | **0.900836** | 0.969407 |
| **Label-wise Binary Accuracy** *(known labels)* | **0.851792** | 0.886864 | **0.844059** | 0.845120 |
| **Hamming Loss** *(known labels under U-Ignore)* | **0.148208** | 0.113136 | **0.155941** | 0.154880 |
| **Exact Match Ratio** *(known-label mask)* | **0.123964** | 0.186825 | **0.128713** | 0.168317 |
| **Exact Match Ratio** *(strict complete rows, 0 `-1`s)* | **0.117239** *(23,789 / 38,132 rows)* | 0.157300 | **0.128713** *(202 / 202 rows)* | 0.168317 |

### Notes on Accuracy, Hamming Loss, and Exact Match Ratio
- **Label-wise Binary Accuracy & Hamming Loss (`1 - Accuracy`):** Computed over the `510,237` known `(sample, label)` entries in Development (`2,828` in Official Validation) so `-1` uncertain labels are excluded under `U-Ignore`. Because many CheXpert labels are low-prevalence negatives (`<10%` positive), high per-label binary accuracy (`~0.85`) can coexist with modest Macro F1 (`0.45`).
- **Exact Match Ratio:** Very strict in 14-label chest X-ray classification because all 14 conditions must be simultaneously correct on a patient scan. For Development rows containing `-1` uncertain entries (`14,343` rows), both the known-mask variant (`0.123964`) and the strict 14-known complete-row subset (`0.117239` across `23,789` rows) are reported.

---

## 4. Per-Class Performance Metrics (Dev-Tuned Thresholds)

### 4A. Development Split (`data/manifests/chexpert_dev_clean.csv`, `N = 38,132`)

| Disease Label | Threshold | ROC-AUC | PR-AUC (AP) | Precision | Sensitivity (Recall) | Specificity | F1-score | Pos | Neg | Uncertain (`-1`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| No Finding | 0.21 | 0.877430 | 0.472533 | 0.435430 | 0.611273 | 0.921361 | 0.508581 | 3,442 | 34,690 | 0 |
| Enlarged Cardiomediastinum | 0.13 | 0.690109 | 0.148683 | 0.155935 | 0.276515 | 0.919253 | 0.199415 | 1,848 | 34,255 | 2,029 |
| Cardiomegaly | 0.26 | 0.875167 | 0.585422 | 0.532188 | 0.615562 | 0.919144 | 0.570847 | 4,781 | 31,995 | 1,356 |
| Lung Opacity | 0.35 | 0.731681 | 0.697759 | 0.598269 | 0.899855 | 0.393873 | 0.718706 | 18,663 | 18,605 | 864 |
| Lung Lesion | 0.13 | 0.789167 | 0.200291 | 0.249501 | 0.268049 | 0.969114 | 0.258442 | 1,399 | 36,521 | 212 |
| Edema | 0.29 | 0.851834 | 0.670709 | 0.551022 | 0.776986 | 0.761050 | 0.644780 | 9,820 | 26,018 | 2,294 |
| Consolidation | 0.14 | 0.755649 | 0.201392 | 0.188758 | 0.461719 | 0.834743 | 0.267966 | 2,560 | 30,740 | 4,832 |
| Pneumonia | 0.10 | 0.778399 | 0.122891 | 0.184793 | 0.211454 | 0.975206 | 0.197227 | 908 | 34,161 | 3,063 |
| Atelectasis | 0.26 | 0.721270 | 0.355650 | 0.307118 | 0.631633 | 0.683768 | 0.413285 | 5,861 | 26,411 | 5,860 |
| Pneumothorax | 0.16 | 0.868731 | 0.517795 | 0.476801 | 0.578174 | 0.934159 | 0.522617 | 3,537 | 34,082 | 513 |
| Pleural Effusion | 0.35 | 0.887544 | 0.843127 | 0.722362 | 0.858655 | 0.755871 | 0.784634 | 15,402 | 20,821 | 1,909 |
| Pleural Other | 0.10 | 0.811356 | 0.081215 | 0.155709 | 0.097192 | 0.993457 | 0.119681 | 463 | 37,290 | 379 |
| Fracture | 0.17 | 0.781868 | 0.178552 | 0.232361 | 0.292977 | 0.960394 | 0.259172 | 1,495 | 36,535 | 102 |
| Support Devices | 0.41 | 0.881662 | 0.884620 | 0.820328 | 0.881690 | 0.753168 | 0.849903 | 21,283 | 16,651 | 198 |

### 4B. Official Validation Split (`data/manifests/chexpert_official_valid_clean.csv`, `N = 202`)

| Disease Label | Threshold | ROC-AUC | PR-AUC (AP) | Precision | Sensitivity (Recall) | Specificity | F1-score | Pos | Neg | Note |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| No Finding | 0.21 | 0.879152 | 0.419724 | 0.395833 | 0.730769 | 0.835227 | 0.513514 | 26 | 176 | — |
| Enlarged Cardiomediastinum | 0.13 | 0.534217 | 0.580820 | 0.705882 | 0.114286 | 0.948454 | 0.196721 | 105 | 97 | Strong prevalence shift (`51.98%` vs `5.12%` dev) |
| Cardiomegaly | 0.26 | 0.827206 | 0.773106 | 1.000000 | 0.272727 | 1.000000 | 0.428571 | 66 | 136 | — |
| Lung Opacity | 0.35 | 0.903670 | 0.936523 | 0.814516 | 0.863248 | 0.729412 | 0.838174 | 117 | 85 | — |
| Lung Lesion | 0.13 | 0.910448 | 0.052632 | 0.000000 | 0.000000 | 0.960199 | 0.000000 | 1 | 201 | Single positive (`N=1`) |
| Edema | 0.29 | 0.936756 | 0.815498 | 0.666667 | 0.904762 | 0.881250 | 0.767677 | 42 | 160 | — |
| Consolidation | 0.14 | 0.921507 | 0.671945 | 0.542857 | 0.593750 | 0.905882 | 0.567164 | 32 | 170 | — |
| Pneumonia | 0.10 | 0.806701 | 0.185307 | 0.142857 | 0.125000 | 0.969072 | 0.133333 | 8 | 194 | Low support (`pos=8`) |
| Atelectasis | 0.26 | 0.746247 | 0.591164 | 0.585714 | 0.546667 | 0.771654 | 0.565517 | 75 | 127 | — |
| Pneumothorax | 0.16 | 0.800733 | 0.340568 | 0.266667 | 0.571429 | 0.943590 | 0.363636 | 7 | 195 | Low support (`pos=7`) |
| Pleural Effusion | 0.35 | 0.930367 | 0.875939 | 0.772727 | 0.796875 | 0.891304 | 0.784615 | 64 | 138 | — |
| Pleural Other | 0.10 | 0.945274 | 0.083333 | 0.000000 | 0.000000 | 0.985075 | 0.000000 | 1 | 201 | Single positive (`N=1`) |
| Fracture | 0.17 | **Unavailable** | **Unavailable** | 0.000000 | 0.000000 | 0.965347 | 0.000000 | 0 | 202 | Zero positive examples in official valid |
| Support Devices | 0.41 | 0.928018 | 0.925698 | 0.828571 | 0.878788 | 0.825243 | 0.852941 | 99 | 103 | — |

---

## 5. Unavailable / Caveated Metrics and Reasons

1. **`Fracture` ROC-AUC & PR-AUC on Official Validation (`data/manifests/chexpert_official_valid_clean.csv`):** Mathematically undefined (`None`) because there are `0` positive `Fracture` labels (`support_positive=0`, `support_negative=202`). The 14-class Development split (`N=38,132`) has `1,495` positive `Fracture` samples and yields `0.781868` ROC-AUC.
2. **Development Per-Sample Inference Latency:** Not recorded inside `.resume.pt` when probabilities were saved on Tesla T4; live CPU inference latency measured across all `202` Official Validation images averaged `140.76 ms/image` (`median 134.59 ms`, `p95 154.58 ms`).
3. **Training Split Precision / F1 / Final Epoch Curves beyond Epoch 4:** Training stopped after Epoch 4 out of 15 planned epochs; metrics reported reflect Epochs 1–4 only.

---

## 6. Generated Files & Reproduction Command

- [reports/densenet121_complete_evaluation_report.md](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/reports/densenet121_complete_evaluation_report.md)
- [reports/densenet121_per_class_metrics.csv](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/reports/densenet121_per_class_metrics.csv)
- [reports/densenet121_overall_metrics.json](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/reports/densenet121_overall_metrics.json)
- [plots/densenet121_roc_curves.png](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/plots/densenet121_roc_curves.png)
- [plots/densenet121_pr_curves.png](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/plots/densenet121_pr_curves.png)
- [plots/densenet121_confusion_matrices.png](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/plots/densenet121_confusion_matrices.png)
- [plots/densenet121_confusion_matrices_official.png](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/plots/densenet121_confusion_matrices_official.png)
- [plots/densenet121_training_history.png](file:///C:/Users/Bhanu%20Teja/Downloads/chest-xray-intelligence-platform-main/chest-xray-intelligence-platform-main/plots/densenet121_training_history.png)

Reproduce identically from the repository root:

```powershell
.\backend\.venv\Scripts\python.exe .\scripts\generate_densenet121_evaluation.py
```
