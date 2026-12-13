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
from app.ml.checkpoint_loader import ModelArchitecture
from app.ml.constants import AI_CLINICAL_DISCLAIMER, INTEGRATION_TEST_WARNING
from app.ml.inference_service import InferenceEngine
from app.schemas.prediction import (
    ModelComparisonEntry,
    PredictionCompareResponse,
    PredictionResponse,
    PredictionResultItem,
)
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
    model_architecture: ModelArchitecture | None = None,
) -> Prediction:
    """Execute model inference for an existing Prediction row and persist disease scores."""
    xray = get_xray_or_404(db, prediction.xray_image_id)
    target_arch = model_architecture or inference_engine.resolve_architecture(
        prediction.model_name,
        prediction.model_version,
    )
    prediction.status = PredictionStatus.PROCESSING
    db.commit()

    try:
        raw_bytes = storage.read_bytes(xray.storage_key)
        output = inference_engine.run_prediction(
            raw_bytes,
            xray.file_format,
            model_architecture=target_arch,
        )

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
    model_architecture: ModelArchitecture = "densenet121",
) -> Prediction:
    xray = get_xray_or_404(db, xray_image_id)
    model_status = inference_engine.get_model_status(model_architecture)
    if not model_status.inference_available:
        record_audit_log(
            db,
            user_id=current_user.id,
            action="PREDICTION_BLOCKED_MODEL_UNAVAILABLE",
            resource_type="xray_image",
            resource_id=str(xray.id),
            ip_address=ip_address,
            details={
                "model_architecture": model_architecture,
                "status_code": model_status.status_code,
            },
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
            "model_architecture": model_architecture,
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
        model_architecture=model_architecture,
    )


def compare_predictions_for_xray(
    db: Session,
    *,
    xray_image_id: uuid.UUID,
    storage: PrivateStorageService,
    inference_engine: InferenceEngine,
    settings: Settings,
    current_user: User,
    ip_address: str | None = None,
) -> PredictionCompareResponse:
    """Run both DenseNet-121 and Swin-Tiny for side-by-side comparison without silent fallback."""
    xray = get_xray_or_404(db, xray_image_id)
    entries: dict[ModelArchitecture, ModelComparisonEntry] = {}

    for arch in ("densenet121", "swin_t"):
        arch_key: ModelArchitecture = arch
        status = inference_engine.get_model_status(arch_key)
        if not status.inference_available:
            entries[arch_key] = ModelComparisonEntry(
                architecture=arch_key,
                available=False,
                status_code=status.status_code,
                message=status.message,
                prediction=None,
            )
            continue
        try:
            pred = create_prediction(
                db,
                xray_image_id=xray.id,
                storage=storage,
                inference_engine=inference_engine,
                settings=settings,
                current_user=current_user,
                ip_address=ip_address,
                model_architecture=arch_key,
            )
            entries[arch_key] = ModelComparisonEntry(
                architecture=arch_key,
                available=True,
                status_code=status.status_code,
                message=status.message,
                prediction=serialize_prediction(pred),
            )
        except ModelUnavailableError as exc:
            entries[arch_key] = ModelComparisonEntry(
                architecture=arch_key,
                available=False,
                status_code=status.status_code,
                message=exc.message,
                prediction=None,
            )

    dense_entry = entries["densenet121"]
    swin_entry = entries["swin_t"]
    if not dense_entry.available and not swin_entry.available:
        raise ModelUnavailableError(
            "Neither DenseNet-121 nor Swin-Tiny is available for inference in current runtime mode."
        )

    top_agreement: bool | None = None
    overlap: list[str] = []
    if dense_entry.prediction is not None and swin_entry.prediction is not None:
        dense_ordered = sorted(dense_entry.prediction.results, key=lambda r: r.rank)
        swin_ordered = sorted(swin_entry.prediction.results, key=lambda r: r.rank)
        if dense_ordered and swin_ordered:
            top_agreement = dense_ordered[0].disease_label == swin_ordered[0].disease_label
        dense_pos = {r.disease_label for r in dense_ordered if r.is_positive}
        swin_pos = {r.disease_label for r in swin_ordered if r.is_positive}
        overlap = [r.disease_label for r in dense_ordered if r.disease_label in dense_pos & swin_pos]

    is_mock = bool(
        (dense_entry.prediction and dense_entry.prediction.is_mock_or_test_mode)
        or (swin_entry.prediction and swin_entry.prediction.is_mock_or_test_mode)
    )
    disclaimer = INTEGRATION_TEST_WARNING if is_mock else AI_CLINICAL_DISCLAIMER

    record_audit_log(
        db,
        user_id=current_user.id,
        action="PREDICTION_COMPARISON_EXECUTED",
        resource_type="xray_image",
        resource_id=str(xray.id),
        ip_address=ip_address,
        details={
            "densenet121_available": dense_entry.available,
            "swin_t_available": swin_entry.available,
            "top_agreement": top_agreement,
        },
    )
    db.commit()

    return PredictionCompareResponse(
        xray_image_id=xray.id,
        patient_id=xray.patient_id,
        densenet121=dense_entry,
        swin_t=swin_entry,
        top_agreement=top_agreement,
        positive_label_overlap=overlap,
        disclaimer=disclaimer,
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
