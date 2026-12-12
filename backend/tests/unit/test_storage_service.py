"""Unit tests for private storage confinement and path-traversal protection."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.exceptions import NotFoundError, ValidationError
from app.services.storage_service import PrivateStorageService


def test_storage_saves_reads_and_blocks_traversal(tmp_path: Path) -> None:
    storage = PrivateStorageService(tmp_path / "private_store")
    storage.save_bytes("xrays/p1/sample.png", b"binary-content")
    assert storage.read_bytes("xrays/p1/sample.png") == b"binary-content"

    with pytest.raises(ValidationError):
        storage.save_bytes("../escape.png", b"bad")

    with pytest.raises(ValidationError):
        storage.read_bytes("/etc/passwd")

    with pytest.raises(NotFoundError):
        storage.read_bytes("xrays/p1/missing.png")
