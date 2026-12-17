"""Domain exceptions mapped cleanly to HTTP responses without leaking internals."""

from __future__ import annotations

from fastapi import status


class DomainError(Exception):
    """Base application error carrying safe user-facing detail and status code."""

    status_code: int = status.HTTP_400_BAD_REQUEST
    error_code: str = "DOMAIN_ERROR"

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if status_code is not None:
            self.status_code = status_code
        if error_code is not None:
            self.error_code = error_code


class AuthenticationError(DomainError):
    status_code = status.HTTP_401_UNAUTHORIZED
    error_code = "AUTHENTICATION_FAILED"


class AuthorizationError(DomainError):
    status_code = status.HTTP_403_FORBIDDEN
    error_code = "FORBIDDEN"


class NotFoundError(DomainError):
    status_code = status.HTTP_404_NOT_FOUND
    error_code = "NOT_FOUND"


class ConflictError(DomainError):
    status_code = status.HTTP_409_CONFLICT
    error_code = "CONFLICT"


class ValidationError(DomainError):
    status_code = 422
    error_code = "VALIDATION_ERROR"


class InvalidImageError(DomainError):
    status_code = status.HTTP_400_BAD_REQUEST
    error_code = "INVALID_IMAGE"


class ModelUnavailableError(DomainError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    error_code = "MODEL_UNAVAILABLE"


class RateLimitError(DomainError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    error_code = "RATE_LIMIT_EXCEEDED"
