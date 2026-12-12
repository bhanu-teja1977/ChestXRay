"""Shared pytest fixtures for unit and PostgreSQL integration tests."""

from __future__ import annotations

import secrets
from collections.abc import Generator
from pathlib import Path

import pytest
from app.api.deps import get_inference_engine, get_storage_service
from app.core.config import Settings, get_settings
from app.core.security import hash_password
from app.db.base import Base
from app.db.models import User, UserRole
from app.db.session import get_db
from app.main import create_app
from app.ml.inference_service import InferenceEngine
from app.services.storage_service import PrivateStorageService
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker


@pytest.fixture(scope="session")
def test_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    base_settings = get_settings()
    test_db_url = base_settings.TEST_DATABASE_URL or base_settings.DATABASE_URL
    if "cxr_platform_test" not in test_db_url:
        raise RuntimeError(
            "TEST_DATABASE_URL must target isolated cxr_platform_test database."
        )
    storage_dir = tmp_path_factory.mktemp("test_storage")
    return Settings(
        APP_NAME="CXR Test Platform",
        ENVIRONMENT="test",
        DATABASE_URL=test_db_url,
        TEST_DATABASE_URL=test_db_url,
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        STORAGE_ROOT=str(storage_dir),
        MODEL_RUNTIME_MODE="integration_test",
        MODEL_CHECKPOINT_PATH=str(storage_dir / "nonexistent_densenet.pt"),
        SWIN_CHECKPOINT_PATH=str(storage_dir / "nonexistent_swin.pt"),
        INFERENCE_EXECUTION_MODE="inprocess",
    )


@pytest.fixture(scope="session")
def test_engine(test_settings: Settings):
    if test_settings.DATABASE_URL.startswith("sqlite"):
        engine = create_engine(
            test_settings.DATABASE_URL,
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()
    else:
        engine = create_engine(test_settings.DATABASE_URL, pool_pre_ping=True)

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    yield engine
    Base.metadata.drop_all(bind=engine)
    engine.dispose()


@pytest.fixture()
def db_session(test_engine, test_settings: Settings) -> Generator[Session]:
    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, expire_on_commit=False
    )
    with test_engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            if test_settings.DATABASE_URL.startswith("sqlite"):
                conn.execute(text(f'DELETE FROM "{table.name}"'))
            else:
                conn.execute(text(f'TRUNCATE TABLE "{table.name}" RESTART IDENTITY CASCADE'))
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture()
def test_storage(tmp_path: Path) -> PrivateStorageService:
    return PrivateStorageService(tmp_path / "storage")


@pytest.fixture()
def integration_client(
    test_settings: Settings,
    db_session: Session,
    test_storage: PrivateStorageService,
) -> Generator[TestClient]:
    app = create_app(custom_settings=test_settings)
    engine = InferenceEngine(test_settings)

    def _override_db() -> Generator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_storage_service] = lambda: test_storage
    app.dependency_overrides[get_inference_engine] = lambda: engine

    with TestClient(app) as client:
        yield client


@pytest.fixture()
def strict_mode_client(
    test_settings: Settings,
    db_session: Session,
    test_storage: PrivateStorageService,
) -> Generator[TestClient]:
    strict_settings = test_settings.model_copy(update={"MODEL_RUNTIME_MODE": "strict"})
    app = create_app(custom_settings=strict_settings)
    engine = InferenceEngine(strict_settings)

    def _override_db() -> Generator[Session]:
        yield db_session

    app.dependency_overrides[get_db] = _override_db
    app.dependency_overrides[get_settings] = lambda: strict_settings
    app.dependency_overrides[get_storage_service] = lambda: test_storage
    app.dependency_overrides[get_inference_engine] = lambda: engine

    with TestClient(app) as client:
        yield client


@pytest.fixture()
def clinician_account(db_session: Session) -> tuple[User, str]:
    raw_password = "ClinicianTest!Pass2026"
    user = User(
        email="clinician.test@example.org",
        full_name="Dr. Maya Lin",
        hashed_password=hash_password(raw_password),
        role=UserRole.HEALTHCARE_PROFESSIONAL,
        department="Thoracic Radiology",
        license_number="LIC-RAD-101",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user, raw_password


@pytest.fixture()
def admin_account(db_session: Session) -> tuple[User, str]:
    raw_password = "AdminTest!Pass2026"
    user = User(
        email="admin.test@example.org",
        full_name="System Admin",
        hashed_password=hash_password(raw_password),
        role=UserRole.ADMIN,
        department="Clinical Informatics",
        is_active=True,
    )
    db_session.add(user)
    db_session.commit()
    db_session.refresh(user)
    return user, raw_password
