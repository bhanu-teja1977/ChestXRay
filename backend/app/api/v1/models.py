"""AI model status, research summary, and allowlisted plot streaming endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Response

from app.api.deps import get_inference_engine, require_roles
from app.core.config import Settings, get_settings
from app.db.models import User, UserRole
from app.ml.inference_service import InferenceEngine
from app.schemas.prediction import ModelsOverviewResponse
from app.schemas.research import ResearchSummaryResponse
from app.services.dashboard_service import _to_model_status_schema
from app.services.research_service import (
    get_allowlisted_research_plot_bytes,
    get_research_summary,
)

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


@router.get("/research-summary", response_model=ResearchSummaryResponse)
def read_research_summary(
    _: User = Depends(CLINICAL_USERS),
    settings: Settings = Depends(get_settings),
) -> ResearchSummaryResponse:
    return get_research_summary(api_prefix=settings.API_V1_PREFIX)


@router.get("/research-plots/{plot_key}")
def read_research_plot(
    plot_key: str,
    _: User = Depends(CLINICAL_USERS),
) -> Response:
    content, media_type = get_allowlisted_research_plot_bytes(plot_key)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "private, max-age=300",
            "Content-Disposition": f'inline; filename="{plot_key}.png"',
        },
    )
