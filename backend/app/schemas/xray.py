"""X-ray image upload and metadata schemas."""

from __future__ import annotations

import uuid
from datetime import date, datetime

from pydantic import BaseModel, ConfigDict


class XrayImageResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    patient_id: uuid.UUID
    uploaded_by_id: uuid.UUID
    original_filename: str
    content_type: str
    file_format: str
    file_size_bytes: int
    sha256_checksum: str
    width: int
    height: int
    color_mode: str
    modality: str
    view_position: str | None = None
    clinical_indication: str | None = None
    study_date: date | None = None
    validation_status: str
    image_url: str
    created_at: datetime
