"""AI inference prediction endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, status
from sqlalchemy.orm import Session

from app.api.deps import (
    get_client_ip,
    get_inference_engine,
    get_storage_service,
    require_roles,
)
from app.core.config import Settings, get_settings
from app.db.models import User, UserRole
from app.db.session import get_db
from app.ml.inference_service import InferenceEngine
from app.schemas.prediction import (
    PredictionCompareRequest,
    PredictionCompareResponse,
    PredictionCreateRequest,
    PredictionResponse,
    PredictionResultItem,
    PredictionStatusResponse,
)
from app.services.prediction_service import (
    compare_predictions_for_xray,
    create_prediction,
    get_prediction_or_404,
    serialize_prediction,
)
from app.services.storage_service import PrivateStorageService

router = APIRouter(prefix="/predictions", tags=["Predictions"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.post("", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED)
def run_prediction(
    payload: PredictionCreateRequest,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> PredictionResponse:
    prediction = create_prediction(
        db,
        xray_image_id=payload.xray_image_id,
        storage=storage,
        inference_engine=inference_engine,
        settings=settings,
        current_user=current_user,
        ip_address=ip_address,
        model_architecture=payload.model_architecture,
    )
    return serialize_prediction(prediction)


@router.post("/compare", response_model=PredictionCompareResponse, status_code=status.HTTP_201_CREATED)
def compare_models(
    payload: PredictionCompareRequest,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> PredictionCompareResponse:
    return compare_predictions_for_xray(
        db,
        xray_image_id=payload.xray_image_id,
        storage=storage,
        inference_engine=inference_engine,
        settings=settings,
        current_user=current_user,
        ip_address=ip_address,
    )


@router.get("/{prediction_id}", response_model=PredictionResponse)
def get_prediction(
    prediction_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> PredictionResponse:
    return serialize_prediction(get_prediction_or_404(db, prediction_id))


@router.get("/{prediction_id}/status", response_model=PredictionStatusResponse)
def get_prediction_status(
    prediction_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> PredictionStatusResponse:
    pred = get_prediction_or_404(db, prediction_id)
    return PredictionStatusResponse(
        id=pred.id,
        status=pred.status,
        model_name=pred.model_name,
        model_version=pred.model_version,
        runtime_mode=pred.runtime_mode,
        is_mock_or_test_mode=pred.is_mock_or_test_mode,
        is_trained_model=pred.is_trained_model,
        inference_time_ms=pred.inference_time_ms,
        error_message=pred.error_message,
        created_at=pred.created_at,
        completed_at=pred.completed_at,
    )


@router.get("/{prediction_id}/results", response_model=list[PredictionResultItem])
def get_prediction_results(
    prediction_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
) -> list[PredictionResultItem]:
    pred = get_prediction_or_404(db, prediction_id)
    ordered = sorted(pred.results, key=lambda r: r.rank)
    return [PredictionResultItem.model_validate(r) for r in ordered]
