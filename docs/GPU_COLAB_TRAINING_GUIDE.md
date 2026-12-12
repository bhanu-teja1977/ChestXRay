# GPU & Google Colab Training Guide — Full CheXpert-v1.0-small

This guide provides the verified, disconnect-safe workflow for training **DenseNet-121** on the complete CheXpert Small dataset (`152,895` train / `38,132` dev / `202` official valid) on **Google Colab** or any **CUDA GPU** machine.

> **Important Rules Preserved:**
> - Patient-level 80/20 train/dev separation (`0` overlap) is enforced by `scripts/prepare_chexpert.py`.
> - Official `valid.csv` (`202` frontal radiographs) is **never** used for training, model selection, or threshold tuning; it is evaluated once at the end.
> - Training saves both the **best dev checkpoint (`--output`)** and **full resume state (`--resume-checkpoint`, default `<output>.resume.pt`)** atomically after every epoch so disconnected Colab sessions resume at the exact next epoch with optimizer, scheduler, AMP scaler, and history preserved.

---

## 1. Portable Dependencies

On Google Colab (where `torch` + CUDA are preinstalled), install only missing lightweight dependencies or install from [requirements-gpu.txt](../requirements-gpu.txt):

```bash
pip install -q pydicom pydantic pydantic-settings scikit-learn matplotlib opencv-python-headless
```

On a standalone Linux/Windows CUDA server:

```bash
pip install -r requirements-gpu.txt
```

---

## 2. Google Colab Setup (Fast Local SSD + Persistent Google Drive)

1. **Upload or clone** this repository into Google Drive (e.g. `/content/drive/MyDrive/chest-xray-intelligence-platform-main`) or clone directly into `/content/` while saving outputs to Google Drive.
2. **Place `chexpert.zip`** (or extracted dataset) in Google Drive once, then **extract to local Colab SSD (`/content/CheXpert-v1.0-small`)** — never stream 191,000 JPEGs directly over Google Drive FUSE during training, as Drive FUSE I/O is ~10x slower.
3. **Store manifests, checkpoints, resume files, and logs on Google Drive** (`/content/drive/MyDrive/cxr_runs/`) so nothing is lost if Colab disconnects.

---

## 3. Step-by-Step Verified GPU Commands

### Step 0 — Verify CUDA GPU & VRAM

```bash
python -c "import torch; print('cuda:', torch.cuda.is_available(), '| count:', torch.cuda.device_count(), '| name:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none', '| vram_gb:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2) if torch.cuda.is_available() else 0)"
```

*(Recommended: `>= 8 GB` VRAM for `--batch-size 32 --amp`; if using an 8 GB GPU and memory is tight, reduce `--batch-size 16`.)*

### Step 1 — Prepare Patient-Disjoint Manifests (Run Once)

```bash
python scripts/prepare_chexpert.py \
  --dataset-root /content/CheXpert-v1.0-small \
  --output-dir /content/drive/MyDrive/cxr_runs/manifests \
  --stats-output /content/drive/MyDrive/cxr_runs/reports/dataset_statistics.json
```

Verify the summary reports:
- `Training records (80%): 152895 (51627 patients)`
- `Development records (20%): 38132 (12907 patients)`
- `Official valid records: 202 (200 patients)`
- `patient_overlap_train_dev=0`, `missing_image_paths=0`

### Step 2 — Experiment A: Unweighted Full-Dataset Baseline (`U-Ignore`, Disconnect-Safe)

Using `--resume` from the start is safe on both the first run and any resumed run after a Colab disconnect:

```bash
python train.py \
  --model densenet121 \
  --train-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_train_clean.csv \
  --val-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_dev_clean.csv \
  --dataset-root /content/CheXpert-v1.0-small \
  --output /content/drive/MyDrive/cxr_runs/exp_a_full/densenet121_full_unweighted.pt \
  --resume-checkpoint /content/drive/MyDrive/cxr_runs/exp_a_full/densenet121_full_unweighted.resume.pt \
  --artifacts-dir /content/drive/MyDrive/cxr_runs/exp_a_full \
  --dataset-name CheXpert-v1.0-small \
  --version 2.1.0-full-unweighted \
  --epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --lr-patience 2 \
  --patience 5 \
  --grad-clip 1.0 \
  --uncertainty-policy U-Ignore \
  --pos-weight-mode none \
  --device cuda \
  --num-workers 4 \
  --seed 42 \
  --imagenet-init \
  --amp \
  --resume
```

### Step 3 — Evaluate Experiment A (Dev Split + Untouched Official Validation)

```bash
# 3a. Evaluate on full 38,132-image dev split (rare-class statistical power)
python backend/ml/evaluate.py \
  --model densenet121 \
  --checkpoint /content/drive/MyDrive/cxr_runs/exp_a_full/densenet121_full_unweighted.pt \
  --test-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_dev_clean.csv \
  --dataset-root /content/CheXpert-v1.0-small \
  --output-dir /content/drive/MyDrive/cxr_runs/exp_a_full/eval_dev \
  --plots-dir /content/drive/MyDrive/cxr_runs/exp_a_full/eval_dev/plots \
  --batch-size 64 \
  --num-workers 4 \
  --device cuda

# 3b. Final held-out evaluation on untouched 202-image official valid split (using dev-tuned thresholds stored in checkpoint)
python backend/ml/evaluate.py \
  --model densenet121 \
  --checkpoint /content/drive/MyDrive/cxr_runs/exp_a_full/densenet121_full_unweighted.pt \
  --test-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_official_valid_clean.csv \
  --dataset-root /content/CheXpert-v1.0-small \
  --output-dir /content/drive/MyDrive/cxr_runs/exp_a_full/eval_official \
  --plots-dir /content/drive/MyDrive/cxr_runs/exp_a_full/eval_official/plots \
  --batch-size 64 \
  --num-workers 4 \
  --device cuda
```

### Step 4 — Controlled `sqrt_balanced` Comparison (Run ONLY After Experiment A Finishes)

Uses the exact same patient-disjoint split (`chexpert_train_clean.csv`, `chexpert_dev_clean.csv`), seed (`42`), optimizer, schedule, and separate output directory:

```bash
python train.py \
  --model densenet121 \
  --train-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_train_clean.csv \
  --val-csv /content/drive/MyDrive/cxr_runs/manifests/chexpert_dev_clean.csv \
  --dataset-root /content/CheXpert-v1.0-small \
  --output /content/drive/MyDrive/cxr_runs/exp_b_sqrt_full/densenet121_full_sqrt.pt \
  --resume-checkpoint /content/drive/MyDrive/cxr_runs/exp_b_sqrt_full/densenet121_full_sqrt.resume.pt \
  --artifacts-dir /content/drive/MyDrive/cxr_runs/exp_b_sqrt_full \
  --dataset-name CheXpert-v1.0-small \
  --version 2.1.0-full-sqrt \
  --epochs 15 \
  --batch-size 32 \
  --lr 1e-4 \
  --weight-decay 1e-4 \
  --lr-patience 2 \
  --patience 5 \
  --grad-clip 1.0 \
  --uncertainty-policy U-Ignore \
  --pos-weight-mode sqrt_balanced \
  --pos-weight-max 5.0 \
  --device cuda \
  --num-workers 4 \
  --seed 42 \
  --imagenet-init \
  --amp \
  --resume
```

Then evaluate Experiment B on `eval_dev` and `eval_official` using the same `backend/ml/evaluate.py` commands (never tuning thresholds on `official_valid`).

---

## 4. Deploying the Winning GPU Checkpoint Back to the Platform

1. Back up the current local checkpoint before replacing it:
   ```bash
   cp checkpoints/densenet121_cxr.pt checkpoints/densenet121_cxr_subset_backup.pt
   ```
2. Copy the selected GPU checkpoint into `checkpoints/densenet121_cxr.pt` and `artifacts/models/densenet121_chexpert_best.pt`.
3. Restart the FastAPI backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) and verify `/api/v1/health` returns `"inference_available": true, "is_trained_model": true`.
