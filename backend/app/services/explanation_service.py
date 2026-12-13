"""Grad-CAM explainability artifact generation and retrieval service."""

from __future__ import annotations

import uuid

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.exceptions import NotFoundError, ValidationError
from app.db.models import ExplainabilityArtifact, Prediction, PredictionStatus, User
from app.ml.inference_service import InferenceEngine
from app.schemas.explanation import ExplanationArtifactResponse
from app.services.audit_service import record_audit_log
from app.services.prediction_service import get_prediction_or_404
from app.services.storage_service import PrivateStorageService
from app.services.xray_service import get_xray_or_404


def serialize_explanation(
    artifact: ExplainabilityArtifact,
    *,
    xray_image_id: uuid.UUID,
    api_prefix: str = "/api/v1",
) -> ExplanationArtifactResponse:
    return ExplanationArtifactResponse(
        id=artifact.id,
        prediction_id=artifact.prediction_id,
        disease_label=artifact.disease_label,
        method=artifact.method,
        target_layer=artifact.target_layer,
        heatmap_width=artifact.heatmap_width,
        heatmap_height=artifact.heatmap_height,
        is_test_artifact=artifact.is_test_artifact,
        disclaimer=artifact.disclaimer,
        original_image_url=f"{api_prefix}/xrays/{xray_image_id}/file",
        heatmap_image_url=f"{api_prefix}/explanations/artifacts/{artifact.id}/file?variant=heatmap",
        overlay_image_url=f"{api_prefix}/explanations/artifacts/{artifact.id}/file?variant=overlay",
        created_at=artifact.created_at,
    )


def generate_gradcam_artifact(
    db: Session,
    *,
    prediction_id: uuid.UUID,
    disease_label: str,
    force_regenerate: bool,
    storage: PrivateStorageService,
    inference_engine: InferenceEngine,
    current_user: User,
    ip_address: str | None = None,
) -> tuple[ExplainabilityArtifact, uuid.UUID]:
    prediction = get_prediction_or_404(db, prediction_id)
    if prediction.status != PredictionStatus.COMPLETED:
        raise ValidationError(
            "Grad-CAM explanations can only be generated for completed predictions."
        )

    existing = db.execute(
        select(ExplainabilityArtifact).where(
            ExplainabilityArtifact.prediction_id == prediction.id,
            ExplainabilityArtifact.disease_label == disease_label,
            ExplainabilityArtifact.method == "Grad-CAM",
        )
    ).scalar_one_or_none()

    if existing is not None and not force_regenerate:
        return existing, prediction.xray_image_id

    xray = get_xray_or_404(db, prediction.xray_image_id)
    raw_bytes = storage.read_bytes(xray.storage_key)
    model_architecture = inference_engine.resolve_architecture(
        prediction.model_name,
        prediction.model_version,
    )

    cam_output, status, disclaimer = inference_engine.run_gradcam(
        raw_bytes=raw_bytes,
        file_format=xray.file_format,
        disease_label=disease_label,
        model_architecture=model_architecture,
    )

    artifact_id = existing.id if existing else uuid.uuid4()
    heatmap_key = f"explanations/{prediction.id}/{artifact_id}_heatmap.png"
    overlay_key = f"explanations/{prediction.id}/{artifact_id}_overlay.png"
    storage.save_bytes(heatmap_key, cam_output.heatmap_png_bytes)
    storage.save_bytes(overlay_key, cam_output.overlay_png_bytes)

    if existing is not None:
        existing.target_layer = cam_output.target_layer
        existing.heatmap_storage_key = heatmap_key
        existing.overlay_storage_key = overlay_key
        existing.heatmap_width = cam_output.width
        existing.heatmap_height = cam_output.height
        existing.is_test_artifact = status.is_mock_or_test_mode
        existing.disclaimer = disclaimer
        artifact = existing
    else:
        artifact = ExplainabilityArtifact(
            id=artifact_id,
            prediction_id=prediction.id,
            disease_label=disease_label,
            method="Grad-CAM",
            target_layer=cam_output.target_layer,
            heatmap_storage_key=heatmap_key,
            overlay_storage_key=overlay_key,
            heatmap_width=cam_output.width,
            heatmap_height=cam_output.height,
            is_test_artifact=status.is_mock_or_test_mode,
            disclaimer=disclaimer,
        )
        db.add(artifact)
        db.flush()

    record_audit_log(
        db,
        user_id=current_user.id,
        action="EXPLANATION_GENERATED",
        resource_type="explainability_artifact",
        resource_id=str(artifact.id),
        ip_address=ip_address,
        details={
            "prediction_id": str(prediction.id),
            "model_architecture": model_architecture,
            "disease_label": disease_label,
            "is_test_artifact": status.is_mock_or_test_mode,
        },
    )
    db.commit()
    db.refresh(artifact)
    return artifact, prediction.xray_image_id


def list_prediction_explanations(
    db: Session,
    prediction_id: uuid.UUID,
) -> tuple[Prediction, list[ExplainabilityArtifact]]:
    prediction = get_prediction_or_404(db, prediction_id)
    stmt = (
        select(ExplainabilityArtifact)
        .where(ExplainabilityArtifact.prediction_id == prediction.id)
        .order_by(ExplainabilityArtifact.created_at.desc())
    )
    artifacts = list(db.execute(stmt).scalars().all())
    return prediction, artifacts


def get_artifact_file_bytes(
    db: Session,
    *,
    artifact_id: uuid.UUID,
    variant: str,
    storage: PrivateStorageService,
) -> tuple[bytes, str]:
    artifact = db.get(ExplainabilityArtifact, artifact_id)
    if artifact is None:
        raise NotFoundError("Explainability artifact not found.")
    if variant == "heatmap":
        return storage.read_bytes(artifact.heatmap_storage_key), "image/png"
    if variant == "overlay":
        return storage.read_bytes(artifact.overlay_storage_key), "image/png"
    raise ValidationError("Invalid variant. Must be 'heatmap' or 'overlay'.")
