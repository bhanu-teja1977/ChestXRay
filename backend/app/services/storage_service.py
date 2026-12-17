"""Private storage service supporting confined local disk and private Supabase buckets."""

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import Literal

import httpx

from app.core.exceptions import DomainError, NotFoundError, ValidationError


def normalize_storage_key(storage_key: str) -> str:
    """Validate storage key strictly against path traversal and malformed separators."""
    if not storage_key or "\x00" in storage_key or "\\" in storage_key or storage_key.startswith("/"):
        raise ValidationError("Invalid storage key.")
    pure = PurePosixPath(storage_key)
    if ".." in pure.parts or "." in pure.parts or not pure.parts:
        raise ValidationError("Invalid storage key.")
    return "/".join(pure.parts)


class PrivateStorageService:
    """Manage private binary storage under local disk or a private object bucket."""

    def __init__(
        self,
        root_dir: Path,
        *,
        backend: Literal["local", "supabase"] = "local",
        supabase_url: str | None = None,
        supabase_service_key: str | None = None,
        supabase_bucket: str = "cxr-private-storage",
    ) -> None:
        self.backend = backend
        self.root_dir = root_dir.resolve()
        if self.backend == "local":
            self.root_dir.mkdir(parents=True, exist_ok=True)
        self.supabase_url = (supabase_url or "").rstrip("/")
        self.supabase_service_key = supabase_service_key or ""
        self.supabase_bucket = supabase_bucket.strip("/") or "cxr-private-storage"

    def _resolve_safe_path(self, storage_key: str) -> Path:
        clean_key = normalize_storage_key(storage_key)
        candidate = (self.root_dir / clean_key).resolve()
        if self.root_dir != candidate and self.root_dir not in candidate.parents:
            raise ValidationError("Storage key escaped storage root.")
        return candidate

    def _supabase_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.supabase_service_key}",
            "apikey": self.supabase_service_key,
        }

    def save_bytes(self, storage_key: str, data: bytes) -> str:
        clean_key = normalize_storage_key(storage_key)
        if self.backend == "supabase":
            url = f"{self.supabase_url}/storage/v1/object/{self.supabase_bucket}/{clean_key}"
            headers = {
                **self._supabase_headers(),
                "x-upsert": "true",
                "Content-Type": "application/octet-stream",
            }
            try:
                res = httpx.post(url, content=data, headers=headers, timeout=30.0)
            except httpx.HTTPError as exc:
                raise DomainError(
                    "Unable to persist artifact to private object storage.",
                    status_code=503,
                    error_code="STORAGE_UNAVAILABLE",
                ) from exc
            if res.status_code not in (200, 201):
                raise DomainError(
                    f"Private object storage upload failed (HTTP {res.status_code}).",
                    status_code=502,
                    error_code="STORAGE_WRITE_FAILED",
                )
            return clean_key

        target = self._resolve_safe_path(clean_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return clean_key

    def read_bytes(self, storage_key: str) -> bytes:
        clean_key = normalize_storage_key(storage_key)
        if self.backend == "supabase":
            url = f"{self.supabase_url}/storage/v1/object/authenticated/{self.supabase_bucket}/{clean_key}"
            try:
                res = httpx.get(url, headers=self._supabase_headers(), timeout=30.0)
            except httpx.HTTPError as exc:
                raise DomainError(
                    "Unable to read artifact from private object storage.",
                    status_code=503,
                    error_code="STORAGE_UNAVAILABLE",
                ) from exc
            if res.status_code in (400, 404):
                raise NotFoundError("Stored imaging artifact not found.")
            if res.status_code != 200:
                raise DomainError(
                    f"Private object storage read failed (HTTP {res.status_code}).",
                    status_code=502,
                    error_code="STORAGE_READ_FAILED",
                )
            return res.content

        target = self._resolve_safe_path(clean_key)
        if not target.is_file():
            raise NotFoundError("Stored imaging artifact not found.")
        return target.read_bytes()
