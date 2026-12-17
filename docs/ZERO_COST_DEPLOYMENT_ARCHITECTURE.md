# Zero-Cost Deployment Architecture & Status

This document records the verified zero-cost (`$0/month`) infrastructure already provisioned, why free PaaS container hosts are incompatible with dual PyTorch inference, and the Oracle Cloud Always Free Ampere A1 deployment architecture prepared for completing public deployment.

---

## 1. Provisioned Zero-Cost Infrastructure (`$0/month`)

| Component | Provider | Identifier / Target | Verification Status |
|---|---|---|---|
| Frontend Hosting Config | Vercel | Project `cxr-intelligence-platform` (`prj_GFCzRIo5cfWz7IuHdmgfGKC5gDqJ`), linked to `bhanu-teja1977/ChestXRay` (`rootDirectory: frontend`, Vite) | Created; awaiting backend HTTPS URL for `VITE_API_BASE_URL` before production build |
| Managed PostgreSQL | Supabase (Free Tier) | Project `cxr-intelligence-platform` (`ivqwoxgzvtdfhdptdkpw`, `ap-south-1`, Session Pooler) | Verified `ACTIVE_HEALTHY` and live SQL connectivity (`DB_OK`) |
| Private Object Storage | Supabase Storage | Private bucket `cxr-private-storage` (`public: false`, 20 MB/file cap) | Created and verified HTTP `200` via service secret |
| Private ML Checkpoints | Hugging Face Hub | Private model repo `Bhanuteja1977/cxr-intelligence-checkpoints` | Uploaded & verified exact LFS SHA-256 digests (`49397D8EE2...` DenseNet-121, `CA603A82AA...` Swin-Tiny) |

---

## 2. Why Card-Free PaaS Free Tiers Cannot Run the Dual-Model Backend

Measured CPU dual-model footprint (`DenseNet-121` + `Swin-Tiny` + Grad-CAM in `backend/.venv`):
- Working set: **772.9 MB**
- Private commit: **1,047.5 MB (~1.05 GB)**

Evaluated hosts under strict `$0/month` policy:
- **Hugging Face Docker Space (`cpu-basic`):** Live API (`POST /api/repos/create`) returned HTTP `402`: Docker/Gradio Spaces on `cpu-basic` require a `$9/month` PRO subscription.
- **Render Free (`512 MB`) / Back4App Free (`256 MB`):** Insufficient RAM; loading both PyTorch models + Grad-CAM results in OOM kill (`SIGKILL`).
- **Koyeb / Northflank / Modal / Cloud Run / Azure:** Require payment card verification and/or cap card-free tiers at `<= 512 MB` RAM.
- **Colab / Kaggle:** Excluded because interactive notebooks are ephemeral and violate public API persistence/ToS.

---

## 3. Oracle Cloud Infrastructure (OCI) Always Free Ampere A1 Architecture

### Account & Local Tooling Audit
- Checked local host: `.oci/`, `.ssh/`, and `oci` CLI are all **missing** (`no pre-existing OCI account found`).
- **OCI Always Free Strict Tier (`VM.Standard.A1.Flex`, Ubuntu 24.04 ARM64):**
  - Strictly Always Free allowance: `1,500 OCPU-hours` + `9,000 GB-hours/month` = **2 OCPUs + 12 GB RAM running 24/7 at `$0.00/month`** (no PAYG upgrade required).
  - External human gate required: Oracle Cloud registration (`https://cloud.oracle.com`) enforces CAPTCHA/identity checks and a temporary `~$1` card verification hold (voided automatically; prepaid/virtual cards are rejected by Oracle).

### Verified ARM64 (`linux/aarch64`) Package Compatibility
Queried directly against `https://download.pytorch.org/whl/cpu` and PyPI:
- `torch==2.15.0+cpu` -> `torch-2.15.0+cpu-cp313-cp313-manylinux_2_28_aarch64.whl` (14 aarch64 builds available)
- `torchvision==0.29.2+cpu` -> `torchvision-0.29.2+cpu-py3-none-manylinux_2_28_aarch64.whl`
- `opencv-python-headless`, `psycopg2-binary`, `scikit-learn`, `cryptography`, `bcrypt`, `numpy`, `pillow` -> official `manylinux_*_aarch64.whl` available
- `pydicom==3.0.2` -> `py3-none-any.whl`

### Prepared Production Artifacts
- `deploy/oci/docker-compose.oci.yml`: Single-host ARM64 compose running `Dockerfile` internally on port `7860` (`--workers 1`, CPU mode, strict checkpoint validation, persistent named volume for the 139 MiB checkpoints) behind `caddy:2.9-alpine` (`80/443`).
- `deploy/oci/Caddyfile`: Automatic Let's Encrypt TLS termination (works with `<OCI_PUBLIC_IP>.sslip.io` or a custom domain), 25 MB request body ceiling for 20 MB CXR uploads, 180s inference timeouts, and HTTP security headers.
- `deploy/oci/setup_oci_arm64.sh`: Idempotent Ubuntu ARM64 setup script configuring Docker, UFW/Oracle `iptables` (`22`, `80`, `443` only), build/startup, and `/api/v1/health/ready` polling.

---

## 4. Exact Execution Steps Once an OCI Always Free ARM64 VM Is Provisioned

1. In Oracle Cloud Console, create an Always Free **Compute → Instance**:
   - Image: **Ubuntu 24.04 Minimal aarch64** (or 22.04 Minimal aarch64)
   - Shape: **VM.Standard.A1.Flex** with **2 OCPUs** and **12 GB RAM** (Always Free eligible)
   - VCN Security List ingress rules: allow TCP **22** (restricted to operator IP if preferred), **80**, and **443** (`0.0.0.0/0`)
2. SSH into the ARM64 VM, clone `https://github.com/bhanu-teja1977/ChestXRay.git`, create `deploy/oci/.env.oci` (never commit secrets), and run:
   ```bash
   chmod +x deploy/oci/setup_oci_arm64.sh
   ./deploy/oci/setup_oci_arm64.sh
   ```
3. Confirm `https://<API_DOMAIN>/api/v1/health/ready` returns HTTP `200` with both `densenet121` and `swin_t` ready.
4. Set `VITE_API_BASE_URL=https://<API_DOMAIN>` on Vercel project `prj_GFCzRIo5cfWz7IuHdmgfGKC5gDqJ`, trigger production Vercel deployment, verify CORS matches the assigned `.vercel.app` origin, and run end-to-end synthetic phantom verification.
