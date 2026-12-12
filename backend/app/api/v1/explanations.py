"""Grad-CAM explainability generation and authenticated artifact streaming endpoints."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, Query, Response, status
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
from app.schemas.explanation import ExplanationArtifactResponse, ExplanationRequest
from app.services.explanation_service import (
    generate_gradcam_artifact,
    get_artifact_file_bytes,
    list_prediction_explanations,
    serialize_explanation,
)
from app.services.storage_service import PrivateStorageService

router = APIRouter(tags=["Explainability"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.post(
    "/predictions/{prediction_id}/explanations",
    response_model=ExplanationArtifactResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_explanation(
    prediction_id: uuid.UUID,
    payload: ExplanationRequest,
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
    inference_engine: InferenceEngine = Depends(get_inference_engine),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> ExplanationArtifactResponse:
    artifact, xray_image_id = generate_gradcam_artifact(
        db,
        prediction_id=prediction_id,
        disease_label=payload.disease_label,
        force_regenerate=payload.force_regenerate,
        storage=storage,
        inference_engine=inference_engine,
        current_user=current_user,
        ip_address=ip_address,
    )
    return serialize_explanation(
        artifact,
        xray_image_id=xray_image_id,
        api_prefix=settings.API_V1_PREFIX,
    )


@router.get(
    "/predictions/{prediction_id}/explanations",
    response_model=list[ExplanationArtifactResponse],
)
def get_explanations(
    prediction_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> list[ExplanationArtifactResponse]:
    prediction, artifacts = list_prediction_explanations(db, prediction_id)
    return [
        serialize_explanation(
            art,
            xray_image_id=prediction.xray_image_id,
            api_prefix=settings.API_V1_PREFIX,
        )
        for art in artifacts
    ]


@router.get("/explanations/artifacts/{artifact_id}/file")
def get_explanation_artifact_file(
    artifact_id: uuid.UUID,
    variant: str = Query(default="overlay", pattern="^(heatmap|overlay)$"),
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
) -> Response:
    content, media_type = get_artifact_file_bytes(
        db, artifact_id=artifact_id, variant=variant, storage=storage
    )
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'inline; filename="{artifact_id}_{variant}.png"',
        },
    )
