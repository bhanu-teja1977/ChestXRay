"""Dashboard summary and recent predictions endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.deps import get_inference_engine, require_roles
from app.db.models import User, UserRole
from app.db.session import get_db
from app.ml.inference_service import InferenceEngine
from app.schemas.dashboard import DashboardSummaryResponse, RecentPredictionSummary
from app.services.dashboard_service import get_dashboard_summary, get_recent_predictions

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.get("/summary", response_model=DashboardSummaryResponse)
def dashboard_summary(
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
) -> DashboardSummaryResponse:
    return get_dashboard_summary(db, inference_engine)


@router.get("/recent-predictions", response_model=list[RecentPredictionSummary])
def recent_predictions(
    limit: int = Query(default=10, ge=1, le=50),
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> list[RecentPredictionSummary]:
    return get_recent_predictions(db, limit=limit)
