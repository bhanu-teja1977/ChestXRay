"""AI model status and threshold inspection endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_inference_engine, require_roles
from app.db.models import User, UserRole
from app.ml.inference_service import InferenceEngine
from app.schemas.prediction import ModelsOverviewResponse
from app.services.dashboard_service import _to_model_status_schema

router = APIRouter(prefix="/models", tags=["Models"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.get("/status", response_model=ModelsOverviewResponse)
def read_models_status(
    _: User = Depends(CLINICAL_USERS),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
) -> ModelsOverviewResponse:
    return ModelsOverviewResponse(
        primary_model=_to_model_status_schema(inference_engine.get_primary_status()),
        comparison_model=_to_model_status_schema(inference_engine.get_comparison_status()),
    )
