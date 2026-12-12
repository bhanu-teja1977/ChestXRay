"""AI prediction and model status schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from app.db.models import PredictionStatus


class PredictionCreateRequest(BaseModel):
    xray_image_id: uuid.UUID


class PredictionResultItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    disease_label: str
    probability: float
    threshold: float
    is_positive: bool
    rank: int


class PredictionStatusResponse(BaseModel):
    id: uuid.UUID
    status: PredictionStatus
    model_name: str
    model_version: str
    runtime_mode: str
    is_mock_or_test_mode: bool
    is_trained_model: bool
    inference_time_ms: float | None = None
    error_message: str | None = None
    created_at: datetime
    completed_at: datetime | None = None


class PredictionResponse(BaseModel):
    id: uuid.UUID
    xray_image_id: uuid.UUID
    patient_id: uuid.UUID
    requested_by_id: uuid.UUID
    status: PredictionStatus
    model_name: str
    model_version: str
    runtime_mode: str
    is_mock_or_test_mode: bool
    is_trained_model: bool
    inference_time_ms: float | None = None
    summary_text: str | None = None
    error_message: str | None = None
    disclaimer: str
    results: list[PredictionResultItem] = []
    created_at: datetime
    completed_at: datetime | None = None


class ModelStatusResponse(BaseModel):
    model_name: str
    architecture: str
    model_version: str
    runtime_mode: str
    inference_available: bool
    is_trained: bool
    is_mock_or_test_mode: bool
    pretrained_backbone_only: bool
    checkpoint_exists: bool
    training_dataset: str | None = None
    status_code: str
    message: str
    instructions: str
    labels: list[str]
    thresholds: dict[str, float]


class ModelsOverviewResponse(BaseModel):
    primary_model: ModelStatusResponse
    comparison_model: ModelStatusResponse
