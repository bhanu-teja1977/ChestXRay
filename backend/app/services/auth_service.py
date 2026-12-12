"""Authentication, token refresh rotation, and logout revocation service."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import AuthenticationError, ConflictError
from app.core.security import (
    create_access_token,
    create_refresh_token,
    decode_token,
    hash_password,
    verify_password,
)
from app.db.models import RevokedToken, User
from app.schemas.auth import TokenResponse, UserCreateRequest, UserResponse
from app.services.audit_service import record_audit_log


def is_token_revoked(db: Session, jti: str) -> bool:
    stmt = select(RevokedToken.id).where(RevokedToken.jti == jti)
    return db.execute(stmt).scalar_one_or_none() is not None


def _revoke_token_record(
    db: Session,
    *,
    jti: str,
    token_type: str,
    user_id: uuid.UUID,
    exp_timestamp: int,
) -> None:
    if is_token_revoked(db, jti):
        return
    db.add(
        RevokedToken(
            jti=jti,
            token_type=token_type,
            user_id=user_id,
            expires_at=datetime.fromtimestamp(exp_timestamp, tz=UTC),
        )
    )


def _issue_token_pair(user: User, settings: Settings) -> TokenResponse:
    access_token, _, _ = create_access_token(
        user_id=str(user.id),
        role=user.role.value,
        email=user.email,
        settings=settings,
    )
    refresh_token, _, _ = create_refresh_token(
        user_id=str(user.id),
        role=user.role.value,
        email=user.email,
        settings=settings,
    )
    return TokenResponse(
        access_token=access_token,
        refresh_token=refresh_token,
        token_type="bearer",
        expires_in_seconds=settings.ACCESS_TOKEN_EXPIRE_MINUTES * 60,
        user=UserResponse.model_validate(user),
    )


def authenticate_user(
    db: Session,
    *,
    email: str,
    password: str,
    settings: Settings,
    ip_address: str | None = None,
) -> TokenResponse:
    normalized_email = email.strip().lower()
    user = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    if user is None or not verify_password(password, user.hashed_password):
        record_audit_log(
            db,
            user_id=user.id if user else None,
            action="AUTH_LOGIN_FAILED",
            resource_type="user",
            resource_id=normalized_email,
            ip_address=ip_address,
            details={"reason": "invalid_credentials"},
        )
        db.commit()
        raise AuthenticationError("Invalid email or password.")

    if not user.is_active:
        record_audit_log(
            db,
            user_id=user.id,
            action="AUTH_LOGIN_BLOCKED_INACTIVE",
            resource_type="user",
            resource_id=str(user.id),
            ip_address=ip_address,
        )
        db.commit()
        raise AuthenticationError("User account is deactivated.")

    user.last_login_at = datetime.now(UTC)
    record_audit_log(
        db,
        user_id=user.id,
        action="AUTH_LOGIN_SUCCESS",
        resource_type="user",
        resource_id=str(user.id),
        ip_address=ip_address,
    )
    db.commit()
    db.refresh(user)
    return _issue_token_pair(user, settings)


def refresh_user_tokens(
    db: Session,
    *,
    refresh_token: str,
    settings: Settings,
    ip_address: str | None = None,
) -> TokenResponse:
    payload = decode_token(refresh_token, settings=settings, expected_type="refresh")
    jti = str(payload["jti"])
    if is_token_revoked(db, jti):
        raise AuthenticationError("Refresh token has been revoked.")

    user_id = uuid.UUID(str(payload["sub"]))
    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User not found or inactive.")

    _revoke_token_record(
        db,
        jti=jti,
        token_type="refresh",
        user_id=user.id,
        exp_timestamp=int(payload["exp"]),
    )
    record_audit_log(
        db,
        user_id=user.id,
        action="AUTH_TOKEN_REFRESH",
        resource_type="user",
        resource_id=str(user.id),
        ip_address=ip_address,
    )
    db.commit()
    return _issue_token_pair(user, settings)


def logout_user(
    db: Session,
    *,
    access_payload: dict,
    refresh_token: str | None,
    user: User,
    settings: Settings,
    ip_address: str | None = None,
) -> None:
    _revoke_token_record(
        db,
        jti=str(access_payload["jti"]),
        token_type="access",
        user_id=user.id,
        exp_timestamp=int(access_payload["exp"]),
    )
    if refresh_token:
        try:
            ref_payload = decode_token(refresh_token, settings=settings, expected_type="refresh")
            if str(ref_payload["sub"]) == str(user.id):
                _revoke_token_record(
                    db,
                    jti=str(ref_payload["jti"]),
                    token_type="refresh",
                    user_id=user.id,
                    exp_timestamp=int(ref_payload["exp"]),
                )
        except AuthenticationError:
            pass

    record_audit_log(
        db,
        user_id=user.id,
        action="AUTH_LOGOUT",
        resource_type="user",
        resource_id=str(user.id),
        ip_address=ip_address,
    )
    db.commit()


def create_user_account(
    db: Session,
    *,
    payload: UserCreateRequest,
    actor: User | None = None,
    ip_address: str | None = None,
) -> User:
    normalized_email = payload.email.strip().lower()
    existing = db.execute(select(User).where(User.email == normalized_email)).scalar_one_or_none()
    if existing is not None:
        raise ConflictError("A user with this email already exists.")

    user = User(
        email=normalized_email,
        full_name=payload.full_name.strip(),
        hashed_password=hash_password(payload.password),
        role=payload.role,
        department=payload.department.strip() if payload.department else None,
        license_number=payload.license_number.strip() if payload.license_number else None,
        is_active=True,
    )
    db.add(user)
    db.flush()
    record_audit_log(
        db,
        user_id=actor.id if actor else user.id,
        action="USER_CREATED",
        resource_type="user",
        resource_id=str(user.id),
        ip_address=ip_address,
        details={"role": user.role.value, "email": user.email},
    )
    db.commit()
    db.refresh(user)
    return user
