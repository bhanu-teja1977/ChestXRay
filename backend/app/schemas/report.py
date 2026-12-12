"""Structured clinical report and review schemas."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from app.db.models import ReviewDecision, ReviewStatus


class ReportCreateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=255)


class ReportUpdateRequest(BaseModel):
    title: str | None = Field(default=None, min_length=3, max_length=255)
    professional_observations: str = Field(max_length=10000)


class ReportReviewRequest(BaseModel):
    decision: ReviewDecision
    comments: str | None = Field(default=None, max_length=4000)


class ReviewItemResponse(BaseModel):
    id: uuid.UUID
    report_id: uuid.UUID
    reviewer_id: uuid.UUID
    reviewer_name: str
    reviewer_email: str
    decision: ReviewDecision
    comments: str | None = None
    reviewed_at: datetime


class ReportPatientReference(BaseModel):
    id: uuid.UUID
    mrn: str
    full_name: str
    date_of_birth: str
    sex: str


class ReportExaminationDetails(BaseModel):
    xray_image_id: uuid.UUID
    original_filename: str
    modality: str
    view_position: str | None = None
    study_date: str | None = None
    clinical_indication: str | None = None
    width: int
    height: int
    image_url: str


class ReportResponse(BaseModel):
    id: uuid.UUID
    prediction_id: uuid.UUID
    patient_id: uuid.UUID
    xray_image_id: uuid.UUID
    author_id: uuid.UUID
    author_name: str
    title: str
    model_name: str
    model_version: str
    is_ai_generated_draft: bool
    is_test_artifact: bool
    ai_draft_impression: str
    predicted_findings: list[dict[str, Any]]
    explainability_references: list[dict[str, Any]]
    professional_observations: str
    review_status: ReviewStatus
    disclaimer: str
    patient_reference: ReportPatientReference
    examination_details: ReportExaminationDetails
    reviews: list[ReviewItemResponse] = []
    created_at: datetime
    updated_at: datetime
