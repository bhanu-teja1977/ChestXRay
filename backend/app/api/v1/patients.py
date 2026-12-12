"""Patient management and clinical history endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, status
from sqlalchemy.orm import Session

from app.api.deps import get_client_ip, require_roles
from app.core.config import Settings, get_settings
from app.db.models import User, UserRole
from app.db.session import get_db
from app.schemas.common import PaginatedResponse
from app.schemas.dashboard import PatientHistoryEntry, PatientHistoryResponse
from app.schemas.patient import PatientCreate, PatientResponse, PatientUpdate
from app.services.explanation_service import serialize_explanation
from app.services.patient_service import (
    create_patient,
    fetch_patient_history_records,
    get_patient_or_404,
    list_patients,
    update_patient,
)
from app.services.prediction_service import serialize_prediction
from app.services.report_service import serialize_report
from app.services.xray_service import serialize_xray_image

router = APIRouter(prefix="/patients", tags=["Patients"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.post("", response_model=PatientResponse, status_code=status.HTTP_201_CREATED)
def register_patient(
    payload: PatientCreate,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    ip_address: str | None = Depends(get_client_ip),
) -> PatientResponse:
    patient = create_patient(db, payload=payload, current_user=current_user, ip_address=ip_address)
    return PatientResponse.model_validate(patient)


@router.get("", response_model=PaginatedResponse[PatientResponse])
def search_patients(
    q: str | None = Query(default=None, max_length=120),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> PaginatedResponse[PatientResponse]:
    return list_patients(db, query=q, page=page, page_size=page_size)


@router.get("/{patient_id}", response_model=PatientResponse)
def get_patient(
    patient_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> PatientResponse:
    return PatientResponse.model_validate(get_patient_or_404(db, patient_id))


@router.patch("/{patient_id}", response_model=PatientResponse)
def patch_patient(
    patient_id: uuid.UUID,
    payload: PatientUpdate,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    ip_address: str | None = Depends(get_client_ip),
) -> PatientResponse:
    patient = update_patient(
        db,
        patient_id=patient_id,
        payload=payload,
        current_user=current_user,
        ip_address=ip_address,
    )
    return PatientResponse.model_validate(patient)


@router.get("/{patient_id}/history", response_model=PatientHistoryResponse)
def get_patient_history(
    patient_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> PatientHistoryResponse:
    patient, xrays = fetch_patient_history_records(db, patient_id)
    entries: list[PatientHistoryEntry] = []
    total_predictions = 0
    total_reports = 0

    for xray in xrays:
        preds = sorted(xray.predictions, key=lambda p: p.created_at, reverse=True)
        total_predictions += len(preds)
        pred_schemas = [serialize_prediction(p) for p in preds]

        explanations = []
        reports = []
        for pred in preds:
            for art in sorted(pred.explainability_artifacts, key=lambda a: a.created_at, reverse=True):
                explanations.append(
                    serialize_explanation(
                        art,
                        xray_image_id=xray.id,
                        api_prefix=settings.API_V1_PREFIX,
                    )
                )
            if pred.report is not None:
                reports.append(serialize_report(pred.report, api_prefix=settings.API_V1_PREFIX))

        total_reports += len(reports)
        entries.append(
            PatientHistoryEntry(
                xray_image=serialize_xray_image(xray, api_prefix=settings.API_V1_PREFIX),
                predictions=pred_schemas,
                explanations=explanations,
                reports=reports,
            )
        )

    return PatientHistoryResponse(
        patient=PatientResponse.model_validate(patient),
        total_xrays=len(xrays),
        total_predictions=total_predictions,
        total_reports=total_reports,
        entries=entries,
    )
