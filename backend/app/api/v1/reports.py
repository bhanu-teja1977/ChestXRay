"""Structured report generation, observation editing, and review endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import get_client_ip, require_roles
from app.core.config import Settings, get_settings
from app.db.models import User, UserRole
from app.db.session import get_db
from app.schemas.report import (
    ReportCreateRequest,
    ReportResponse,
    ReportReviewRequest,
    ReportUpdateRequest,
)
from app.services.report_service import (
    create_report_for_prediction,
    get_report_or_404,
    review_report,
    serialize_report,
    update_report,
)

router = APIRouter(tags=["Reports"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.post(
    "/predictions/{prediction_id}/reports",
    response_model=ReportResponse,
    status_code=status.HTTP_201_CREATED,
)
def generate_report(
    prediction_id: uuid.UUID,
    payload: ReportCreateRequest | None = None,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> ReportResponse:
    report = create_report_for_prediction(
        db,
        prediction_id=prediction_id,
        payload=payload,
        current_user=current_user,
        ip_address=ip_address,
    )
    return serialize_report(report, api_prefix=settings.API_V1_PREFIX)


@router.get("/reports/{report_id}", response_model=ReportResponse)
def get_report(
    report_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> ReportResponse:
    report = get_report_or_404(db, report_id)
    return serialize_report(report, api_prefix=settings.API_V1_PREFIX)


@router.patch("/reports/{report_id}", response_model=ReportResponse)
def patch_report(
    report_id: uuid.UUID,
    payload: ReportUpdateRequest,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> ReportResponse:
    report = update_report(
        db,
        report_id=report_id,
        payload=payload,
        current_user=current_user,
        ip_address=ip_address,
    )
    return serialize_report(report, api_prefix=settings.API_V1_PREFIX)


@router.post("/reports/{report_id}/review", response_model=ReportResponse)
def submit_report_review(
    report_id: uuid.UUID,
    payload: ReportReviewRequest,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> ReportResponse:
    report = review_report(
        db,
        report_id=report_id,
        payload=payload,
        current_user=current_user,
        ip_address=ip_address,
    )
    return serialize_report(report, api_prefix=settings.API_V1_PREFIX)
