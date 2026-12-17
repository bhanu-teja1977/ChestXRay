"""Unit tests for production configuration, private cloud storage adapter, rate limiting, and checkpoint bootstrap."""

from __future__ import annotations

import hashlib
import secrets
from pathlib import Path

import httpx
import pytest
from app.core.config import Settings
from app.core.exceptions import NotFoundError, RateLimitError, ValidationError
from app.core.rate_limit import clear_rate_limit_buckets, enforce_rate_limit
from app.ml.checkpoint_bootstrap import ensure_checkpoint
from app.services.storage_service import PrivateStorageService


def test_settings_normalizes_postgres_url_and_enforces_production_guards() -> None:
    secret = secrets.token_urlsafe(48)
    s = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        DATABASE_URL="postgres://user:pass@db.example.com:5432/cxr?sslmode=require",
        JWT_SECRET_KEY=secret,
        CORS_ORIGINS="https://cxr.vercel.app",
    )
    assert s.DATABASE_URL.startswith("postgresql+psycopg2://")
    assert "sslmode=require" in s.DATABASE_URL

    with pytest.raises(ValueError, match="wildcard"):
        Settings(
            ENVIRONMENT="production",
            DEBUG=False,
            DATABASE_URL="postgresql://user:pass@db.example.com:5432/cxr",
            JWT_SECRET_KEY=secret,
            CORS_ORIGINS="*",
        )

    with pytest.raises(ValueError, match="SUPABASE_URL"):
        Settings(
            ENVIRONMENT="production",
            STORAGE_BACKEND="supabase",
            DATABASE_URL="postgresql://user:pass@db.example.com:5432/cxr",
            JWT_SECRET_KEY=secret,
            CORS_ORIGINS="https://cxr.vercel.app",
        )


def test_rate_limiter_blocks_excess_requests_and_resets() -> None:
    clear_rate_limit_buckets()
    for _ in range(3):
        enforce_rate_limit(scope="auth_login", identifier="10.0.0.5", max_requests=3, window_seconds=60)
    with pytest.raises(RateLimitError):
        enforce_rate_limit(scope="auth_login", identifier="10.0.0.5", max_requests=3, window_seconds=60)
    clear_rate_limit_buckets()


def test_supabase_storage_backend_uses_authenticated_private_bucket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    objects: dict[str, bytes] = {}

    def fake_post(url: str, *, content: bytes, headers: dict[str, str], timeout: float):
        assert "/storage/v1/object/cxr-private-storage/" in url
        assert headers["Authorization"] == "Bearer service-secret"
        key = url.split("/cxr-private-storage/", 1)[1]
        objects[key] = content
        return httpx.Response(200, request=httpx.Request("POST", url))

    def fake_get(url: str, *, headers: dict[str, str], timeout: float):
        assert "/storage/v1/object/authenticated/cxr-private-storage/" in url
        assert headers["Authorization"] == "Bearer service-secret"
        key = url.split("/cxr-private-storage/", 1)[1]
        if key not in objects:
            return httpx.Response(404, request=httpx.Request("GET", url))
        return httpx.Response(200, content=objects[key], request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    monkeypatch.setattr(httpx, "get", fake_get)

    storage = PrivateStorageService(
        tmp_path,
        backend="supabase",
        supabase_url="https://demo.supabase.co",
        supabase_service_key="service-secret",
        supabase_bucket="cxr-private-storage",
    )
    assert storage.save_bytes("xrays/p1/scan.png", b"png-bytes") == "xrays/p1/scan.png"
    assert storage.read_bytes("xrays/p1/scan.png") == b"png-bytes"

    with pytest.raises(NotFoundError):
        storage.read_bytes("xrays/p1/missing.png")
    with pytest.raises(ValidationError):
        storage.read_bytes("../secret.txt")


def test_checkpoint_bootstrap_verifies_sha256_and_rejects_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"valid-checkpoint-binary"
    expected_sha = hashlib.sha256(payload).hexdigest().upper()
    dest = tmp_path / "model.pt"

    class _StreamResp:
        def __init__(self, data: bytes) -> None:
            self._data = data

        def __enter__(self) -> _StreamResp:
            return self

        def __exit__(self, *_args) -> None:
            return None

        def raise_for_status(self) -> None:
            return None

        def iter_bytes(self, chunk_size: int = 1024):
            yield self._data[:5]
            yield self._data[5:]

    monkeypatch.setattr(httpx, "stream", lambda *_a, **_kw: _StreamResp(payload))
    out = ensure_checkpoint(
        dest_path=dest,
        expected_sha256=expected_sha,
        download_url="https://example.invalid/model.pt",
        bearer_token="tok",
    )
    assert out == dest
    assert dest.read_bytes() == payload

    bad_dest = tmp_path / "bad.pt"
    monkeypatch.setattr(httpx, "stream", lambda *_a, **_kw: _StreamResp(b"corrupted"))
    with pytest.raises(ValueError, match="SHA-256"):
        ensure_checkpoint(
            dest_path=bad_dest,
            expected_sha256=expected_sha,
            download_url="https://example.invalid/bad.pt",
        )
    assert not bad_dest.exists()


def test_readiness_endpoint_returns_503_when_strict_checkpoints_missing(tmp_path: Path) -> None:
    from app.api.deps import get_inference_engine
    from app.core.config import get_settings
    from app.db.session import get_db
    from app.main import create_app
    from app.ml.inference_service import InferenceEngine
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    db_file = tmp_path / "ready_test.db"
    test_engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)

    test_settings = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        CORS_ORIGINS="https://cxr.vercel.app",
        MODEL_RUNTIME_MODE="strict",
        MODEL_CHECKPOINT_PATH=str(tmp_path / "missing_dense.pt"),
        SWIN_CHECKPOINT_PATH=str(tmp_path / "missing_swin.pt"),
        REQUIRE_CHECKPOINTS_FOR_READY=True,
    )
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_inference_engine] = lambda: InferenceEngine(test_settings)

    def _override_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        res_health = client.get("/api/v1/health")
        res_ready = client.get("/api/v1/health/ready")
        assert res_health.status_code == 503
        assert res_ready.status_code == 503
    test_engine.dispose()


def test_serverless_fallback_without_torch_reports_degraded_and_rejects_inference(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api.deps import get_inference_engine
    from app.core.config import get_settings
    from app.core.exceptions import ModelUnavailableError
    from app.db.session import get_db
    from app.main import create_app
    from app.ml import checkpoint_loader
    from app.ml.inference_service import InferenceEngine
    from fastapi.testclient import TestClient
    from sqlalchemy import create_engine
    from sqlalchemy.orm import sessionmaker

    monkeypatch.setattr(checkpoint_loader, "is_ml_runtime_available", lambda: False)

    db_file = tmp_path / "serverless_test.db"
    test_engine = create_engine(
        f"sqlite:///{db_file.as_posix()}",
        connect_args={"check_same_thread": False},
    )
    TestSession = sessionmaker(bind=test_engine, autocommit=False, autoflush=False)

    test_settings = Settings(
        ENVIRONMENT="production",
        DEBUG=False,
        DATABASE_URL=f"sqlite:///{db_file.as_posix()}",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        CORS_ORIGINS="https://cxr.vercel.app",
        MODEL_RUNTIME_MODE="strict",
        REQUIRE_CHECKPOINTS_FOR_READY=False,
    )
    engine = InferenceEngine(test_settings)
    app = create_app(test_settings)
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_inference_engine] = lambda: engine

    def _override_db():
        db = TestSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db

    with TestClient(app) as client:
        res_health = client.get("/api/v1/health")
        assert res_health.status_code == 200
        body = res_health.json()
        assert body["status"] == "degraded"
        assert body["inference_available"] is False
        assert body["comparison_inference_available"] is False
        assert client.get("/api/v1/health/ready").status_code == 503

    with pytest.raises(ModelUnavailableError):
        engine.run_prediction(b"raw", "png", model_architecture="densenet121")
    with pytest.raises(ModelUnavailableError):
        engine.run_gradcam(
            raw_bytes=b"raw",
            file_format="png",
            disease_label="Cardiomegaly",
            model_architecture="swin_t",
        )
    test_engine.dispose()

