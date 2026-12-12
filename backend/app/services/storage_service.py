"""Private local storage service preventing path traversal and public URL exposure."""

from __future__ import annotations

from pathlib import Path

from app.core.exceptions import NotFoundError, ValidationError


class PrivateStorageService:
    """Manage private binary storage under a confined root directory."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = root_dir.resolve()
        self.root_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_safe_path(self, storage_key: str) -> Path:
        if not storage_key or storage_key.startswith("/") or ".." in Path(storage_key).parts:
            raise ValidationError("Invalid storage key.")
        candidate = (self.root_dir / storage_key).resolve()
        if self.root_dir != candidate and self.root_dir not in candidate.parents:
            raise ValidationError("Storage key escaped storage root.")
        return candidate

    def save_bytes(self, storage_key: str, data: bytes) -> str:
        target = self._resolve_safe_path(storage_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        return storage_key

    def read_bytes(self, storage_key: str) -> bytes:
        target = self._resolve_safe_path(storage_key)
        if not target.is_file():
            raise NotFoundError("Stored imaging artifact not found.")
        return target.read_bytes()
