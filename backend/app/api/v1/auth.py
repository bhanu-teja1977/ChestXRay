"""Authentication endpoints: login, refresh, logout, profile, and admin user creation."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_client_ip,
    get_current_auth_context,
    get_current_user,
    require_roles,
)
from app.core.config import Settings, get_settings
from app.core.rate_limit import enforce_rate_limit
from app.db.models import User, UserRole
from app.db.session import get_db
from app.schemas.auth import (
    LoginRequest,
    LogoutRequest,
    RefreshRequest,
    TokenResponse,
    UserCreateRequest,
    UserResponse,
)
from app.schemas.common import MessageResponse
from app.services.auth_service import (
    authenticate_user,
    create_user_account,
    logout_user,
    refresh_user_tokens,
)

router = APIRouter(prefix="/auth", tags=["Authentication"])


@router.post("/login", response_model=TokenResponse)
def login(
    payload: LoginRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> TokenResponse:
    if settings.RATE_LIMIT_ENABLED:
        enforce_rate_limit(
            scope="auth_login",
            identifier=ip_address or "unknown",
            max_requests=settings.RATE_LIMIT_AUTH_PER_MINUTE,
        )
    return authenticate_user(
        db,
        email=payload.email,
        password=payload.password,
        settings=settings,
        ip_address=ip_address,
    )


@router.post("/refresh", response_model=TokenResponse)
def refresh(
    payload: RefreshRequest,
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> TokenResponse:
    if settings.RATE_LIMIT_ENABLED:
        enforce_rate_limit(
            scope="auth_refresh",
            identifier=ip_address or "unknown",
            max_requests=settings.RATE_LIMIT_AUTH_PER_MINUTE,
        )
    return refresh_user_tokens(
        db,
        refresh_token=payload.refresh_token,
        settings=settings,
        ip_address=ip_address,
    )


@router.post("/logout", response_model=MessageResponse)
def logout(
    payload: LogoutRequest | None = None,
    auth_ctx: tuple[User, dict[str, Any]] = Depends(get_current_auth_context),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> MessageResponse:
    user, access_payload = auth_ctx
    logout_user(
        db,
        access_payload=access_payload,
        refresh_token=payload.refresh_token if payload else None,
        user=user,
        settings=settings,
        ip_address=ip_address,
    )
    return MessageResponse(message="Logged out successfully.")


@router.get("/me", response_model=UserResponse)
def read_current_user(current_user: User = Depends(get_current_user)) -> UserResponse:
    return UserResponse.model_validate(current_user)


@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user(
    payload: UserCreateRequest,
    admin_user: User = Depends(require_roles(UserRole.ADMIN)),
    db: Session = Depends(get_db),
    ip_address: str | None = Depends(get_client_ip),
) -> UserResponse:
    user = create_user_account(db, payload=payload, actor=admin_user, ip_address=ip_address)
    return UserResponse.model_validate(user)
