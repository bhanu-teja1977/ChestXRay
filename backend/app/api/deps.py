"""FastAPI dependency injection helpers for auth, RBAC, DB, storage, and ML engine."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from functools import lru_cache
from typing import Any

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.core.config import Settings, get_settings
from app.core.exceptions import AuthenticationError, AuthorizationError
from app.core.security import decode_token
from app.db.models import User, UserRole
from app.db.session import get_db
from app.ml.inference_service import InferenceEngine
from app.services.auth_service import is_token_revoked
from app.services.storage_service import PrivateStorageService

bearer_scheme = HTTPBearer(auto_error=False)


@lru_cache(maxsize=1)
def get_inference_engine() -> InferenceEngine:
    return InferenceEngine(get_settings())


def get_storage_service(settings: Settings = Depends(get_settings)) -> PrivateStorageService:
    return PrivateStorageService(
        settings.resolved_storage_root,
        backend=settings.STORAGE_BACKEND,
        supabase_url=settings.SUPABASE_URL,
        supabase_service_key=settings.SUPABASE_SERVICE_ROLE_KEY,
        supabase_bucket=settings.SUPABASE_STORAGE_BUCKET,
    )


def get_client_ip(request: Request) -> str | None:
    if request.client:
        return request.client.host
    return None


def get_current_auth_context(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> tuple[User, dict[str, Any]]:
    if credentials is None or credentials.scheme.lower() != "bearer":
        raise AuthenticationError("Authentication credentials were not provided.")

    payload = decode_token(credentials.credentials, settings=settings, expected_type="access")
    jti = str(payload["jti"])
    if is_token_revoked(db, jti):
        raise AuthenticationError("Session token has been revoked.")

    try:
        user_id = uuid.UUID(str(payload["sub"]))
    except ValueError as exc:
        raise AuthenticationError("Invalid user identifier in token.") from exc

    user = db.get(User, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User account is inactive or missing.")

    return user, payload


def get_current_user(
    auth_ctx: tuple[User, dict[str, Any]] = Depends(get_current_auth_context),
) -> User:
    return auth_ctx[0]


def require_roles(*allowed_roles: UserRole) -> Callable[[User], User]:
    """Dependency factory enforcing role-based authorization."""

    def _checker(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role not in allowed_roles:
            raise AuthorizationError("Insufficient permissions to perform this operation.")
        return current_user

    return _checker
