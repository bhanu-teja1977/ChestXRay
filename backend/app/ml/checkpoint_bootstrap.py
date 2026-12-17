"""Secure private checkpoint bootstrapper with SHA-256 verification."""

from __future__ import annotations

import hashlib
import logging
import sys
from pathlib import Path

import httpx

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)


def compute_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def ensure_checkpoint(
    *,
    dest_path: Path,
    expected_sha256: str,
    download_url: str | None,
    bearer_token: str | None = None,
    timeout_seconds: float = 180.0,
) -> Path | None:
    """Ensure a checkpoint exists at dest_path matching expected_sha256."""
    normalized_expected = expected_sha256.strip().upper()
    if dest_path.is_file():
        actual = compute_sha256(dest_path)
        if not normalized_expected or actual == normalized_expected:
            logger.info("Verified existing checkpoint at %s (%s).", dest_path.name, actual[:12])
            return dest_path
        logger.warning(
            "Existing checkpoint %s hash mismatch (%s != %s).",
            dest_path.name,
            actual[:12],
            normalized_expected[:12],
        )

    if not download_url:
        logger.warning("Checkpoint %s missing locally and no download URL configured.", dest_path.name)
        return None

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_name(f"{dest_path.name}.download.tmp")
    headers = {"Authorization": f"Bearer {bearer_token.strip()}"} if bearer_token else {}

    digest = hashlib.sha256()
    try:
        with httpx.stream(
            "GET",
            download_url.strip(),
            headers=headers,
            follow_redirects=True,
            timeout=timeout_seconds,
        ) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as out:
                for chunk in response.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        out.write(chunk)
                        digest.update(chunk)

        actual_sha = digest.hexdigest().upper()
        if normalized_expected and actual_sha != normalized_expected:
            raise ValueError(
                f"Downloaded checkpoint '{dest_path.name}' failed SHA-256 verification: "
                f"expected {normalized_expected}, got {actual_sha}."
            )
        tmp_path.replace(dest_path)
        logger.info("Bootstrapped checkpoint %s (%s).", dest_path.name, actual_sha[:12])
        return dest_path
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def bootstrap_all_checkpoints(settings: Settings | None = None) -> None:
    cfg = settings or get_settings()
    if not cfg.CHECKPOINT_BOOTSTRAP_ENABLED:
        logger.info("CHECKPOINT_BOOTSTRAP_ENABLED=false; skipping remote checkpoint fetch.")
        return

    ensure_checkpoint(
        dest_path=cfg.resolved_densenet_checkpoint,
        expected_sha256=cfg.DENSENET_CHECKPOINT_SHA256,
        download_url=cfg.DENSENET_CHECKPOINT_URL,
        bearer_token=cfg.CHECKPOINT_DOWNLOAD_TOKEN,
    )
    ensure_checkpoint(
        dest_path=cfg.resolved_swin_checkpoint,
        expected_sha256=cfg.SWIN_CHECKPOINT_SHA256,
        download_url=cfg.SWIN_CHECKPOINT_URL,
        bearer_token=cfg.CHECKPOINT_DOWNLOAD_TOKEN,
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        bootstrap_all_checkpoints()
    except Exception as exc:
        logger.error("Checkpoint bootstrap failed: %s", exc)
        sys.exit(1)
