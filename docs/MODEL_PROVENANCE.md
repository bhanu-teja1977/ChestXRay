# Model Provenance & External Artifact Storage Guide

This document records cryptographic provenance, training metadata, and repository exclusion rules for the frozen research checkpoints used by the **Chest X-ray Intelligence Platform**.

> **Academic Safety & Research Notice:** Neither checkpoint is a clinically validated medical device. Predictions are AI-assisted decision-support signals only and require interpretation by a qualified healthcare professional.

---

## 1. Frozen Research Checkpoints Inventory

| Artifact Path (Local Runtime Location) | Architecture | Model Version | Best Epoch | Best Dev Loss | Params | Size (Bytes / MiB) | SHA-256 (Uppercase Hex) |
|---|---|---|---:|---:|---:|---:|---|
| `backend/ml/checkpoints/densenet121_full_unweighted.pt` | `densenet121` | `densenet121-cxr-v2.1.0-full-unweighted` | `4` | `0.274511` | `6,968,206` | `28,466,220` (`27.15 MiB`) | `49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8` |
| `backend/ml/checkpoints/densenet121_full_unweighted.resume.pt` | `densenet121` (resume state) | `densenet121-cxr-v2.1.0-full-unweighted` | `4` | `0.274511` | `6,968,206` | `118,235,951` (`112.76 MiB`) | `96432A6110B60C7ED9F85617F6CEF9B7A1E1E99D9556C7896AB6F892636ED187` |
| `backend/ml/checkpoints/swin_t_full_unweighted.pt` | `swin_t` | `swin_t-cxr-vswin-t-cxr-v1.0` | `8` | `0.308257` | `27,530,120` | `110,413,819` (`105.30 MiB`) | `CA603A82AA43818A9DEA6708A9281CAAC7793A1E11542B8DF9C4D45929A97965` |

### Local Verification Commands

**Windows PowerShell 5.1:**
```powershell
Get-FileHash `
  "backend\ml\checkpoints\densenet121_full_unweighted.pt", `
  "backend\ml\checkpoints\densenet121_full_unweighted.resume.pt", `
  "backend\ml\checkpoints\swin_t_full_unweighted.pt" `
  -Algorithm SHA256 | Format-Table -AutoSize
```

**Linux / macOS:**
```bash
sha256sum \
  backend/ml/checkpoints/densenet121_full_unweighted.pt \
  backend/ml/checkpoints/densenet121_full_unweighted.resume.pt \
  backend/ml/checkpoints/swin_t_full_unweighted.pt
```

---

## 2. GitHub & Git LFS Policy Assessment

`git-lfs/3.7.1` was checked in the local toolchain. An explicit size and repository hygiene assessment was conducted before deciding how weights are distributed:

- **`swin_t_full_unweighted.pt` (`110,413,819` B / `105.30 MiB`)** and **`densenet121_full_unweighted.resume.pt` (`118,235,951` B / `112.76 MiB`)** both exceed GitHub's `100 MiB` (`104,857,600` B) hard file-size rejection limit without Git LFS.
- Even though `densenet121_full_unweighted.pt` (`27.15 MiB`) is below `100 MiB`, committing `.pt` binaries directly into standard Git history bloats clone times and couples binary weights to code commits, while enabling Git LFS introduces account-level LFS bandwidth/storage quota dependencies for collaborators.
- **Decision:** All `.pt`, `.pth`, `.resume.pt`, `.epoch1_backup`, `.h5`, `.hdf5`, `.ckpt`, `.safetensors`, and `.zip` files remain excluded in `.gitignore`. Only `backend/ml/checkpoints/.gitkeep` and lightweight structured research evaluation tables/plots (`reports/research/*`, `plots/*`) are committed in Git.

---

## 3. Obtaining & Installing Model Checkpoints (Authorized Users)

Authorized academic reviewers and developers obtain the archived checkpoints and evaluation bundle from the project maintainer's private external storage (Google Drive / Kaggle archive `CXR_COMPLETE_RESEARCH_BACKUP`):

1. Download the verified `.pt` files (`densenet121_full_unweighted.pt` and `swin_t_full_unweighted.pt`) into `backend/ml/checkpoints/`.
2. Optionally place `densenet121_full_unweighted.resume.pt` in `backend/ml/checkpoints/` only if resuming training; it is never loaded by the FastAPI server.
3. Verify the SHA-256 checksums against Section 1 before enabling strict inference mode.
4. Ensure `.env` sets:
   ```dotenv
   MODEL_RUNTIME_MODE="strict"
   MODEL_CHECKPOINT_PATH="./backend/ml/checkpoints/densenet121_full_unweighted.pt"
   SWIN_CHECKPOINT_PATH="./backend/ml/checkpoints/swin_t_full_unweighted.pt"
   MODEL_DEVICE="auto"
   ```
5. Without checkpoints present, the API safely starts with `inference_available: false` (`UNAVAILABLE_NO_TRAINED_CHECKPOINT`) in `strict` mode, or can run `MODEL_RUNTIME_MODE="integration_test"` for automated software-only tests.

---

## 4. Provenance Binding in Research Analytics

At runtime, [research_service.py](../../backend/app/services/research_service.py) checks actual checkpoint files on disk against the expected SHA-256 digests embedded in:

- [reports/research/densenet121_overall_metrics.json](../../reports/research/densenet121_overall_metrics.json) (`49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8`)
- [reports/research/swin_t_overall_metrics.json](../../reports/research/swin_t_overall_metrics.json) (`CA603A82AA43818A9DEA6708A9281CAAC7793A1E11542B8DF9C4D45929A97965`)

This exposes `provenance_verified` on `GET /api/v1/models/research-summary` so the frontend verifies alignment between the loaded inference weights and the displayed evaluation tables.
