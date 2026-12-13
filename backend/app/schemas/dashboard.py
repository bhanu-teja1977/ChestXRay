"""Dashboard and patient history schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from app.db.models import PredictionStatus, ReviewStatus
from app.schemas.explanation import ExplanationArtifactResponse
from app.schemas.patient import PatientResponse
from app.schemas.prediction import ModelStatusResponse, PredictionResponse
from app.schemas.report import ReportResponse
from app.schemas.xray import XrayImageResponse


class RecentPredictionSummary(BaseModel):
    prediction_id: uuid.UUID
    patient_id: uuid.UUID
    patient_name: str
    patient_mrn: str
    xray_image_id: uuid.UUID
    status: PredictionStatus
    model_name: str
    model_version: str
    is_mock_or_test_mode: bool
    top_disease: str | None = None
    top_probability: float | None = None
    positive_labels: list[str] = []
    report_id: uuid.UUID | None = None
    report_review_status: ReviewStatus | None = None
    created_at: datetime


class ActivityLogItem(BaseModel):
    id: uuid.UUID
    action: str
    resource_type: str
    resource_id: str | None = None
    actor_name: str | None = None
    actor_email: str | None = None
    details: dict[str, Any] = {}
    created_at: datetime


class DiseaseDistributionItem(BaseModel):
    disease_label: str
    total_evaluated: int
    positive_count: int
    negative_count: int
    positive_rate: float
    mean_confidence: float


class ModelUsageItem(BaseModel):
    architecture: str
    model_name: str
    prediction_count: int
    trained_prediction_count: int
    mean_inference_time_ms: float | None = None


class DashboardSummaryResponse(BaseModel):
    total_patients: int
    total_xray_images: int
    total_analyzed_images: int
    total_predictions: int
    completed_predictions: int = 0
    pending_reports: int
    approved_reports: int
    rejected_reports: int
    primary_model_status: ModelStatusResponse
    comparison_model_status: ModelStatusResponse
    recent_predictions: list[RecentPredictionSummary]
    recent_activity: list[ActivityLogItem]
    disease_distribution: list[DiseaseDistributionItem] = []
    model_usage: list[ModelUsageItem] = []


class PatientHistoryEntry(BaseModel):
    xray_image: XrayImageResponse
    predictions: list[PredictionResponse] = []
    explanations: list[ExplanationArtifactResponse] = []
    reports: list[ReportResponse] = []


class PatientHistoryResponse(BaseModel):
    patient: PatientResponse
    total_xrays: int
    total_predictions: int
    total_reports: int
    entries: list[PatientHistoryEntry]
