# Security & Privacy Audit Report

**Scope:** Chest X-ray Intelligence Platform (`feat/platform-upgrade-swin-research`)  
**Audit Date:** December 2026  
**Audited Layers:** FastAPI API, JWT Auth & RBAC, Upload Validation, Private Storage, Research Artifact Streaming, Configuration/Secrets, Git & Documentation Hygiene

---

## Summary of Controls Verified

| Domain | Implementation & File Evidence | Status |
|---|---|---|
| **Password Hashing** | `bcrypt` cost factor 12 with minimum 8-character enforcement ([backend/app/core/security.py](../backend/app/core/security.py)) | **PASS** |
| **JWT & Token Revocation** | `HS256` access (`30m`) and refresh (`7d`) JWTs with unique `jti`; refresh rotation and PostgreSQL `revoked_tokens` blacklist checked on every authenticated request ([backend/app/api/deps.py](../backend/app/api/deps.py), [backend/app/services/auth_service.py](../backend/app/services/auth_service.py)) | **PASS** |
| **RBAC Enforcement** | Every patient, X-ray, prediction, Grad-CAM, report, dashboard, and model endpoint requires `UserRole.ADMIN` or `UserRole.HEALTHCARE_PROFESSIONAL`; `POST /api/v1/auth/users` requires `ADMIN`; inactive users rejected ([backend/app/api/v1/auth.py](../backend/app/api/v1/auth.py), [backend/app/api/v1/router.py](../backend/app/api/v1/router.py)) | **PASS** |
| **Upload Validation** | Rejects empty/oversized (`>20 MB`) payloads, verifies PNG (`\x89PNG`), JPEG (`\xff\xd8\xff` + PIL `verify()`), or DICOM (`DICM` preamble / strict `pydicom` pixel read) binary signatures, decodes pixels before saving ([backend/app/services/image_validation.py](../backend/app/services/image_validation.py)) | **PASS** |
| **Private File Storage & Traversal Defense** | `PrivateStorageService._resolve_safe_path()` blocks leading `/`, `..`, and path escapes outside `STORAGE_ROOT`; uploaded X-rays and Grad-CAM PNGs are never exposed via unauthenticated static routes and stream with `Cache-Control: private, no-store` ([backend/app/services/storage_service.py](../backend/app/services/storage_service.py), [backend/app/api/v1/xrays.py](../backend/app/api/v1/xrays.py)) | **PASS** |
| **Research Artifact Allowlist** | `GET /api/v1/models/research-plots/{plot_key}` resolves only keys present in `ALLOWLISTED_RESEARCH_PLOTS` and verifies `resolved_path.is_relative_to(plots_root)`; arbitrary filesystem paths return `404` ([backend/app/services/research_service.py](../backend/app/services/research_service.py)) | **PASS** |
| **CORS & Secrets Configuration** | Explicit origin allowlist (`CORS_ORIGINS`), typed Pydantic `Settings` rejecting placeholder `CHANGE_ME` DB credentials or `<32`-char/`CHANGE_ME` `JWT_SECRET_KEY`, zero hardcoded secrets in `seed_dev.py` ([backend/app/core/config.py](../backend/app/core/config.py), [backend/scripts/seed_dev.py](../backend/scripts/seed_dev.py)) | **PASS** |
| **Safe Error Handling** | Custom `DomainError`, stripped validation details (`RequestValidationError`), and generic 500 JSON responses prevent stack-trace or secret leakage to clients ([backend/app/main.py](../backend/app/main.py)) | **PASS** |
| **Repo & Public Docs Hygiene** | `.env`, `backend/.env`, `*.db`, `datasets/`, `manifests/`, `backend/storage/`, `*.pt`, `*.resume.pt`, `*.epoch1_backup`, `*.zip`, and Playwright artifacts excluded in [`.gitignore`](../.gitignore); public screenshots use a procedural synthetic grayscale phantom (`SYN-PHANTOM-001`) with zero real patient PII or CheXpert radiographs | **PASS** |

---

## Remaining Security & Deployment Recommendations

1. **Client Token Storage (Frontend Architecture Note):** The React SPA stores access and refresh JWTs in `window.localStorage` (`cxr_access_token`, `cxr_refresh_token` in [frontend/src/api/client.ts](../frontend/src/api/client.ts)). For multi-user hospital or internet-facing production deployment, migrate refresh tokens to `HttpOnly; Secure; SameSite=Strict` cookies and keep strict Content-Security-Policy (CSP) headers at the reverse proxy.
2. **TLS & Reverse Proxy Hardening:** Terminate HTTPS at Nginx/Caddy/ALB in production, set `CORS_ORIGINS` strictly to the production origin, rotate `JWT_SECRET_KEY`, and disable or restrict `/docs` and `/redoc` if required by institutional policy.
3. **Database & Backup Isolation:** Run PostgreSQL with least-privilege database user accounts (never `postgres` superuser in production) and separate encrypted object storage (S3/MinIO with server-side encryption) for `STORAGE_ROOT` at scale.
4. **Account Provisioning & Rate Limiting:** Add reverse-proxy or middleware rate limiting on `/api/v1/auth/login` and `/api/v1/xrays/upload` before public exposure.
5. **Diagnostic Boundary:** Maintain strict `MODEL_RUNTIME_MODE=strict` in production and retain `HUMAN_CLINICAL_REVIEW` separation (`Section A` AI Draft vs `Section B` Clinician Review).
