"""API v1 router aggregating all endpoint modules and health probe."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.api.deps import get_inference_engine
from app.api.v1 import auth, dashboard, explanations, models, patients, predictions, reports, xrays
from app.core.config import Settings, get_settings
from app.db.session import get_db
from app.ml.inference_service import InferenceEngine

api_router = APIRouter()

api_router.include_router(auth.router)
api_router.include_router(patients.router)
api_router.include_router(xrays.router)
api_router.include_router(predictions.router)
api_router.include_router(explanations.router)
api_router.include_router(reports.router)
api_router.include_router(dashboard.router)
api_router.include_router(models.router)


@api_router.get("/health", tags=["Health"])
def health_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, object]:
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database connectivity check failed.",
        ) from exc

    primary_status = inference_engine.get_primary_status()
    comparison_status = inference_engine.get_comparison_status()
    if settings.REQUIRE_CHECKPOINTS_FOR_READY and not primary_status.inference_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=primary_status.message,
        )

    return {
        "status": "ok" if primary_status.inference_available else "degraded",
        "database": "connected",
        "environment": settings.ENVIRONMENT,
        "storage_backend": settings.STORAGE_BACKEND,
        "model_runtime_mode": settings.MODEL_RUNTIME_MODE,
        "inference_available": primary_status.inference_available,
        "is_trained_model": primary_status.is_trained,
        "comparison_inference_available": comparison_status.inference_available,
        "comparison_is_trained_model": comparison_status.is_trained,
    }


@api_router.get("/health/ready", tags=["Health"])
def readiness_check(
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
) -> dict[str, object]:
    try:
        db.execute(text("SELECT 1"))
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database readiness check failed.",
        ) from exc

    primary_status = inference_engine.get_primary_status()
    comparison_status = inference_engine.get_comparison_status()
    if not primary_status.inference_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=primary_status.message,
        )
    if settings.REQUIRE_CHECKPOINTS_FOR_READY and not comparison_status.inference_available:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=comparison_status.message,
        )
    return {
        "status": "ready",
        "database": "connected",
        "storage_backend": settings.STORAGE_BACKEND,
        "densenet121": primary_status.status_code,
        "swin_t": comparison_status.status_code,
    }
