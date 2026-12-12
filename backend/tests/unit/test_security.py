"""Unit tests for password hashing and JWT security primitives."""

from __future__ import annotations

import secrets
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from app.core.config import Settings
from app.core.exceptions import AuthenticationError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)


@pytest.fixture()
def sec_settings() -> Settings:
    return Settings(
        DATABASE_URL="postgresql+psycopg2://u:p@localhost:5432/cxr_platform_test",
        JWT_SECRET_KEY=secrets.token_urlsafe(48),
        ACCESS_TOKEN_EXPIRE_MINUTES=15,
        REFRESH_TOKEN_EXPIRE_DAYS=7,
    )


def test_password_hashing_and_verification() -> None:
    raw = "StrongClinicalPass!99"
    hashed = hash_password(raw)
    assert hashed != raw
    assert hashed.startswith("$2b$")
    assert verify_password(raw, hashed) is True
    assert verify_password("WrongPass!", hashed) is False
    assert verify_password("", hashed) is False


def test_short_password_rejected() -> None:
    with pytest.raises(ValueError):
        hash_password("short")


def test_access_and_refresh_token_roundtrip_and_type_check(sec_settings: Settings) -> None:
    access, jti, _ = create_access_token(
        user_id="11111111-1111-1111-1111-111111111111",
        role="HEALTHCARE_PROFESSIONAL",
        email="doc@example.org",
        settings=sec_settings,
    )
    refresh, _, _ = create_refresh_token(
        user_id="11111111-1111-1111-1111-111111111111",
        role="HEALTHCARE_PROFESSIONAL",
        email="doc@example.org",
        settings=sec_settings,
    )

    payload = decode_token(access, settings=sec_settings, expected_type="access")
    assert payload["jti"] == jti
    assert payload["role"] == "HEALTHCARE_PROFESSIONAL"

    with pytest.raises(AuthenticationError):
        decode_token(access, settings=sec_settings, expected_type="refresh")

    with pytest.raises(AuthenticationError):
        decode_token(refresh, settings=sec_settings, expected_type="access")


def test_expired_and_tampered_tokens_rejected(sec_settings: Settings) -> None:
    now = datetime.now(UTC)
    expired = jwt.encode(
        {
            "sub": "11111111-1111-1111-1111-111111111111",
            "role": "ADMIN",
            "type": "access",
            "jti": "expired-jti",
            "iat": int((now - timedelta(hours=2)).timestamp()),
            "exp": int((now - timedelta(hours=1)).timestamp()),
        },
        sec_settings.JWT_SECRET_KEY,
        algorithm=sec_settings.JWT_ALGORITHM,
    )
    with pytest.raises(AuthenticationError, match="expired"):
        decode_token(expired, settings=sec_settings, expected_type="access")

    with pytest.raises(AuthenticationError):
        decode_token("not.a.valid.jwt", settings=sec_settings)
