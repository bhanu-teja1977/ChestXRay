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

    model_status = inference_engine.get_primary_status()
    return {
        "status": "ok",
        "database": "connected",
        "environment": settings.ENVIRONMENT,
        "model_runtime_mode": settings.MODEL_RUNTIME_MODE,
        "inference_available": model_status.inference_available,
        "is_trained_model": model_status.is_trained,
    }
