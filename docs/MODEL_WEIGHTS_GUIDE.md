# Model Weights & Checkpoint Integration Guide

This platform strictly separates **network architecture**, **ImageNet pretraining**, **fine-tuned Chest X-ray weights**, and **integration test doubles**.

When no trained Chest X-ray checkpoint exists, the backend defaults to `MODEL_RUNTIME_MODE=strict`, marks AI inference as **UNAVAILABLE**, and refuses to emit fabricated clinical predictions.

---

## 1. Expected Checkpoint Locations

- **Primary Model (DenseNet-121 — Active Integrated Research Checkpoint):** `./backend/ml/checkpoints/densenet121_full_unweighted.pt` (configured via `MODEL_CHECKPOINT_PATH`, with `MODEL_DEVICE=auto` selecting CUDA when available and CPU otherwise)
- **Resumable Training State (Preserved, Not Loaded at Runtime):** `./backend/ml/checkpoints/densenet121_full_unweighted.resume.pt`
- **Legacy / Prior Local Checkpoint (Preserved):** `./checkpoints/densenet121_cxr.pt`
- **Comparison Model (Swin Transformer):** `./checkpoints/swin_t_cxr.pt` (configured via `SWIN_CHECKPOINT_PATH`)

> **Intermediate Research Checkpoint Notice:** `densenet121_full_unweighted.pt` is an **intermediate research checkpoint** (4 of 15 planned epochs saved in the Colab T4 run, `U-Ignore`, unweighted masked BCE) and is **not** a fully trained or clinically validated diagnostic model. Keep `densenet121_full_unweighted.resume.pt` unmodified to resume Colab training through epoch 15 (`train.py --resume`).

---

## 2. Required Checkpoint Payload Format

Checkpoints saved by `ml/train.py` (or converted from an external fine-tuned run) must be a PyTorch dictionary containing explicit verification metadata so the loader can distinguish genuine fine-tuned CXR checkpoints from random or ImageNet-only backbones:

```python
checkpoint = {
    "architecture": "densenet121",           # or "swin_t"
    "model_version": "densenet121-cxr-v2.0.0",
    "trained_for_cxr": True,                 # MUST be True for strict mode acceptance
    "pretrained_imagenet_only": False,       # MUST be False
    "training_dataset": "CheXpert-v1.0-small",
    "labels": [
        "No Finding", "Enlarged Cardiomediastinum", "Cardiomegaly",
        "Lung Opacity", "Lung Lesion", "Edema", "Consolidation",
        "Pneumonia", "Atelectasis", "Pneumothorax", "Pleural Effusion",
        "Pleural Other", "Fracture", "Support Devices"
    ],
    "thresholds": {
        "No Finding": 0.36,
        "...": 0.50
    },
    "uncertainty_policy": "U-Ignore",
    "input_size": [224, 224],
    "normalization_mean": [0.485, 0.456, 0.406],
    "normalization_std": [0.229, 0.224, 0.225],
    "validation_metrics": {
        "auroc": 0.7233
    },
    "state_dict": model.state_dict(),
}
torch.save(checkpoint, "checkpoints/densenet121_cxr.pt")
```

---

## 3. Stanford CheXpert Dataset Access, Preprocessing & Patient-Disjoint Manifests

CheXpert (`https://stanfordmlgroup.github.io/competitions/chexpert/`) is hosted on Stanford AIMI Redivis (`https://stanford.redivis.com/datasets/5yyj-1a9f6ap0x`) and requires accepting Stanford's Research Use Agreement. Raw radiographs are **never** stored in or redistributed through Git.

### Canonical Label & Preprocessing Rules
- **Labels:** Exact 14-observation CheXpert list (`CHEXPERT_LABELS` in `backend/app/ml/constants.py`). Metadata columns (`Sex`, `Age`, `Frontal/Lateral`, `AP/PA`) are excluded.
- **Image Preprocessing:** Aspect-ratio-preserving `ResizeWithPad((224, 224))` + RGB ImageNet normalization; horizontal flip disabled by default to preserve laterality; conservative `5°` rotation in training; deterministic inference.
- **Uncertainty Policy:** `U-Ignore` (default, masked `BCEWithLogitsLoss` excluding `-1` targets) or `U-Zeros` (`-1 -> 0`).

### Manifest Generation (`scripts/prepare_chexpert.py`)
```bash
backend/.venv/bin/python scripts/prepare_chexpert.py \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output-dir data/manifests \
  --stats-output artifacts/reports/dataset_statistics.json
```
This filters to frontal radiographs, verifies patient IDs and image paths, checks duplicates, creates a **patient-disjoint 80/20 train/dev split** (`chexpert_train_clean.csv`, `chexpert_dev_clean.csv`), and keeps official `valid.csv` strictly separate (`chexpert_official_valid_clean.csv`).

---

## 4. Training, Evaluation & Research Metrics Disclaimer

> **Research vs. Clinical Validation:** Reported AUROC/F1 metrics evaluate prototype model behavior on the CheXpert splits and do **not** constitute clinical validation.

```bash
# Train DenseNet-121 (U-Ignore, ReduceLROnPlateau, early stopping, GPU recommended)
backend/.venv/bin/python train.py \
  --model densenet121 \
  --train-csv data/manifests/chexpert_train_clean.csv \
  --val-csv data/manifests/chexpert_dev_clean.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output checkpoints/densenet121_cxr.pt \
  --artifacts-dir artifacts \
  --epochs 15 --batch-size 32 --lr 1e-4 \
  --uncertainty-policy U-Ignore --device auto --imagenet-init --amp --overwrite

# Evaluate on held-out official validation split (using dev-tuned thresholds stored in checkpoint)
backend/.venv/bin/python backend/ml/evaluate.py \
  --model densenet121 \
  --checkpoint checkpoints/densenet121_cxr.pt \
  --test-csv data/manifests/chexpert_official_valid_clean.csv \
  --dataset-root /path/to/CheXpert-v1.0-small \
  --output-dir artifacts/reports/eval_official \
  --plots-dir artifacts/plots \
  --device auto
```

See [CHEXPERT_TRAINING_IMPROVEMENT_REPORT.md](CHEXPERT_TRAINING_IMPROVEMENT_REPORT.md) for full CPU subset experiment results (`Macro AUROC 0.7021`, `Micro AUROC 0.8049` on 202 official validation images) and hardware limitations.

---

## 5. Integration Test Mode (Software Testing Only)

When real trained weights are unavailable and you need to verify software integration or run automated E2E tests:

- Set `MODEL_RUNTIME_MODE=integration_test`.
- The backend initializes a deterministic fixed-seed `DenseNet121` test double (`densenet121-test-double-v1`).
- Every prediction, Grad-CAM artifact, structured draft report, and UI panel is explicitly labeled as **INTEGRATION TEST MODE — NOT A REAL CLINICAL PREDICTION**.
