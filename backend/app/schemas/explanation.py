"""Grad-CAM explainability schemas."""

from __future__ import annotations

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


class ExplanationRequest(BaseModel):
    disease_label: str = Field(min_length=2, max_length=120)
    force_regenerate: bool = False


class ExplanationArtifactResponse(BaseModel):
    id: uuid.UUID
    prediction_id: uuid.UUID
    disease_label: str
    method: str
    target_layer: str
    heatmap_width: int
    heatmap_height: int
    is_test_artifact: bool
    disclaimer: str
    original_image_url: str
    heatmap_image_url: str
    overlay_image_url: str
    created_at: datetime
