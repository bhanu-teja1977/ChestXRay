"""Application configuration loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BACKEND_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Typed runtime settings for the Chest X-ray Intelligence Platform."""

    model_config = SettingsConfigDict(
        env_file=(str(PROJECT_ROOT / ".env"), str(BACKEND_ROOT / ".env")),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    APP_NAME: str = "Chest X-ray Intelligence Platform"
    ENVIRONMENT: str = "development"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"

    API_V1_PREFIX: str = "/api/v1"
    BACKEND_HOST: str = "127.0.0.1"
    BACKEND_PORT: int = 8000
    CORS_ORIGINS: str = "http://localhost:5173,http://127.0.0.1:5173"

    DATABASE_URL: str
    TEST_DATABASE_URL: str | None = None

    REDIS_URL: str = "redis://localhost:6379/0"
    INFERENCE_EXECUTION_MODE: Literal["inprocess", "celery"] = "inprocess"

    JWT_SECRET_KEY: str
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    REFRESH_TOKEN_EXPIRE_DAYS: int = 7

    STORAGE_ROOT: str = "./backend/storage"
    MAX_UPLOAD_SIZE_BYTES: int = 20 * 1024 * 1024  # 20 MB

    MODEL_RUNTIME_MODE: Literal["strict", "integration_test"] = "strict"
    MODEL_CHECKPOINT_PATH: str = "./backend/ml/checkpoints/densenet121_full_unweighted.pt"
    SWIN_CHECKPOINT_PATH: str = "./backend/ml/checkpoints/swin_t_full_unweighted.pt"
    MODEL_DEVICE: str = "auto"
    DEFAULT_CLASSIFICATION_THRESHOLD: float = 0.5

    @field_validator("JWT_SECRET_KEY")
    @classmethod
    def validate_jwt_secret(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped or stripped == "CHANGE_ME_GENERATE_SECURE_RANDOM_SECRET" or len(stripped) < 32:
            raise ValueError(
                "JWT_SECRET_KEY must be set to a random secret of at least 32 characters."
            )
        return stripped

    @field_validator("DEFAULT_CLASSIFICATION_THRESHOLD")
    @classmethod
    def validate_threshold(cls, value: float) -> float:
        if not 0.0 < value < 1.0:
            raise ValueError("DEFAULT_CLASSIFICATION_THRESHOLD must be strictly between 0 and 1.")
        return value

    @model_validator(mode="after")
    def validate_database_url(self) -> Settings:
        if "CHANGE_ME" in self.DATABASE_URL:
            raise ValueError("DATABASE_URL contains placeholder credentials; configure .env locally.")
        return self

    @property
    def cors_origins_list(self) -> list[str]:
        return [origin.strip() for origin in self.CORS_ORIGINS.split(",") if origin.strip()]

    @property
    def resolved_storage_root(self) -> Path:
        p = Path(self.STORAGE_ROOT)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def resolved_densenet_checkpoint(self) -> Path:
        p = Path(self.MODEL_CHECKPOINT_PATH)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()

    @property
    def resolved_swin_checkpoint(self) -> Path:
        p = Path(self.SWIN_CHECKPOINT_PATH)
        return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()  # type: ignore[call-arg]
