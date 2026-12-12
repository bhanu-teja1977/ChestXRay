"""Background inference tasks executed by Celery workers when enabled."""

from __future__ import annotations

import uuid

from app.core.config import get_settings
from app.db.session import SessionLocal
from app.ml.inference_service import InferenceEngine
from app.services.prediction_service import execute_prediction_record, get_prediction_or_404
from app.services.storage_service import PrivateStorageService
from app.workers.celery_app import celery_app


@celery_app.task(name="cxr.run_prediction")
def run_prediction_task(prediction_id_str: str) -> str:
    settings = get_settings()
    storage = PrivateStorageService(settings.resolved_storage_root)
    engine = InferenceEngine(settings)
    with SessionLocal() as db:
        prediction = get_prediction_or_404(db, uuid.UUID(prediction_id_str))
        execute_prediction_record(
            db,
            prediction=prediction,
            storage=storage,
            inference_engine=engine,
        )
        return str(prediction.id)
