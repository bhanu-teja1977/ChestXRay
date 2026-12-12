"""AI inference orchestration and prediction query service."""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.config import Settings
from app.core.exceptions import ModelUnavailableError, NotFoundError, ValidationError
from app.db.models import Prediction, PredictionResult, PredictionStatus, User
from app.ml.constants import AI_CLINICAL_DISCLAIMER, INTEGRATION_TEST_WARNING
from app.ml.inference_service import InferenceEngine
from app.schemas.prediction import PredictionResponse, PredictionResultItem
from app.services.audit_service import record_audit_log
from app.services.storage_service import PrivateStorageService
from app.services.xray_service import get_xray_or_404

logger = logging.getLogger(__name__)


def serialize_prediction(prediction: Prediction) -> PredictionResponse:
    disclaimer = (
        INTEGRATION_TEST_WARNING if prediction.is_mock_or_test_mode else AI_CLINICAL_DISCLAIMER
    )
    results = sorted(prediction.results, key=lambda r: r.rank)
    return PredictionResponse(
        id=prediction.id,
        xray_image_id=prediction.xray_image_id,
        patient_id=prediction.patient_id,
        requested_by_id=prediction.requested_by_id,
        status=prediction.status,
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        runtime_mode=prediction.runtime_mode,
        is_mock_or_test_mode=prediction.is_mock_or_test_mode,
        is_trained_model=prediction.is_trained_model,
        inference_time_ms=prediction.inference_time_ms,
        summary_text=prediction.summary_text,
        error_message=prediction.error_message,
        disclaimer=disclaimer,
        results=[PredictionResultItem.model_validate(r) for r in results],
        created_at=prediction.created_at,
        completed_at=prediction.completed_at,
    )


def execute_prediction_record(
    db: Session,
    *,
    prediction: Prediction,
    storage: PrivateStorageService,
    inference_engine: InferenceEngine,
) -> Prediction:
    """Execute model inference for an existing Prediction row and persist disease scores."""
    xray = get_xray_or_404(db, prediction.xray_image_id)
    prediction.status = PredictionStatus.PROCESSING
    db.commit()

    try:
        raw_bytes = storage.read_bytes(xray.storage_key)
        output = inference_engine.run_prediction(raw_bytes, xray.file_format)

        # Replace any prior partial results cleanly
        for existing in list(prediction.results):
            db.delete(existing)
        db.flush()

        for score in output.scores:
            db.add(
                PredictionResult(
                    prediction_id=prediction.id,
                    disease_label=score.disease_label,
                    probability=score.probability,
                    threshold=score.threshold,
                    is_positive=score.is_positive,
                    rank=score.rank,
                )
            )

        prediction.status = PredictionStatus.COMPLETED
        prediction.model_name = output.model_name
        prediction.model_version = output.model_version
        prediction.runtime_mode = output.runtime_mode
        prediction.is_mock_or_test_mode = output.is_mock_or_test_mode
        prediction.is_trained_model = output.is_trained_model
        prediction.inference_time_ms = output.inference_time_ms
        prediction.summary_text = output.summary_text
        prediction.error_message = None
        prediction.completed_at = datetime.now(UTC)
        db.commit()
        db.expire_all()
    except ModelUnavailableError as exc:
        prediction.status = PredictionStatus.UNAVAILABLE
        prediction.error_message = exc.message
        prediction.completed_at = datetime.now(UTC)
        db.commit()
        db.expire_all()
        raise
    except Exception as exc:
        logger.exception("Prediction execution failed for prediction_id=%s", prediction.id)
        prediction.status = PredictionStatus.FAILED
        prediction.error_message = "AI inference failed while processing the uploaded X-ray."
        prediction.completed_at = datetime.now(UTC)
        db.commit()
        db.expire_all()
        raise ValidationError(prediction.error_message) from exc

    return get_prediction_or_404(db, prediction.id)


def create_prediction(
    db: Session,
    *,
    xray_image_id: uuid.UUID,
    storage: PrivateStorageService,
    inference_engine: InferenceEngine,
    settings: Settings,
    current_user: User,
    ip_address: str | None = None,
) -> Prediction:
    xray = get_xray_or_404(db, xray_image_id)
    model_status = inference_engine.get_primary_status()
    if not model_status.inference_available:
        record_audit_log(
            db,
            user_id=current_user.id,
            action="PREDICTION_BLOCKED_MODEL_UNAVAILABLE",
            resource_type="xray_image",
            resource_id=str(xray.id),
            ip_address=ip_address,
            details={"status_code": model_status.status_code},
        )
        db.commit()
        raise ModelUnavailableError(model_status.message)

    prediction = Prediction(
        xray_image_id=xray.id,
        patient_id=xray.patient_id,
        requested_by_id=current_user.id,
        status=PredictionStatus.PENDING,
        model_name=model_status.model_name,
        model_version=model_status.model_version,
        runtime_mode=model_status.runtime_mode,
        is_mock_or_test_mode=model_status.is_mock_or_test_mode,
        is_trained_model=model_status.is_trained,
    )
    db.add(prediction)
    db.flush()
    record_audit_log(
        db,
        user_id=current_user.id,
        action="PREDICTION_CREATED",
        resource_type="prediction",
        resource_id=str(prediction.id),
        ip_address=ip_address,
        details={
            "xray_image_id": str(xray.id),
            "runtime_mode": model_status.runtime_mode,
            "is_mock_or_test_mode": model_status.is_mock_or_test_mode,
        },
    )
    db.commit()

    if settings.INFERENCE_EXECUTION_MODE == "celery":
        from app.workers.tasks import run_prediction_task

        run_prediction_task.delay(str(prediction.id))
        return get_prediction_or_404(db, prediction.id)

    return execute_prediction_record(
        db,
        prediction=prediction,
        storage=storage,
        inference_engine=inference_engine,
    )


def get_prediction_or_404(db: Session, prediction_id: uuid.UUID) -> Prediction:
    stmt = (
        select(Prediction)
        .where(Prediction.id == prediction_id)
        .options(selectinload(Prediction.results))
        .execution_options(populate_existing=True)
    )
    prediction = db.execute(stmt).scalar_one_or_none()
    if prediction is None:
        raise NotFoundError("Prediction record not found.")
    return prediction
