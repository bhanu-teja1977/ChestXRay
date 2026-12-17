"""Chest X-ray upload and authenticated media retrieval endpoints."""

from __future__ import annotations

import uuid
from datetime import date

from fastapi import APIRouter, Depends, File, Form, Response, UploadFile, status
from sqlalchemy.orm import Session

from app.api.deps import get_client_ip, get_storage_service, require_roles
from app.core.config import Settings, get_settings
from app.core.rate_limit import enforce_rate_limit
from app.db.models import User, UserRole
from app.db.session import get_db
from app.schemas.xray import XrayImageResponse
from app.services.storage_service import PrivateStorageService
from app.services.xray_service import (
    get_xray_display_bytes,
    get_xray_or_404,
    serialize_xray_image,
    upload_xray_image,
)

router = APIRouter(prefix="/xrays", tags=["X-rays"])
CLINICAL_USERS = require_roles(UserRole.ADMIN, UserRole.HEALTHCARE_PROFESSIONAL)


@router.post("/upload", response_model=XrayImageResponse, status_code=status.HTTP_201_CREATED)
async def upload_xray(
    patient_id: uuid.UUID = Form(...),
    file: UploadFile = File(...),
    view_position: str | None = Form(default=None),
    clinical_indication: str | None = Form(default=None),
    study_date: date | None = Form(default=None),
    current_user: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
    settings: Settings = Depends(get_settings),
    ip_address: str | None = Depends(get_client_ip),
) -> XrayImageResponse:
    if settings.RATE_LIMIT_ENABLED:
        enforce_rate_limit(
            scope="xray_upload",
            identifier=f"{current_user.id}:{ip_address or 'unknown'}",
            max_requests=settings.RATE_LIMIT_UPLOAD_PER_MINUTE,
        )
    raw_bytes = await file.read()
    record = upload_xray_image(
        db,
        storage=storage,
        settings=settings,
        patient_id=patient_id,
        raw_bytes=raw_bytes,
        original_filename=file.filename or "xray.png",
        view_position=view_position,
        clinical_indication=clinical_indication,
        study_date=study_date,
        current_user=current_user,
        ip_address=ip_address,
    )
    return serialize_xray_image(record, api_prefix=settings.API_V1_PREFIX)


@router.get("/{xray_id}", response_model=XrayImageResponse)
def get_xray(
    xray_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    settings: Settings = Depends(get_settings),
) -> XrayImageResponse:
    xray = get_xray_or_404(db, xray_id)
    return serialize_xray_image(xray, api_prefix=settings.API_V1_PREFIX)


@router.get("/{xray_id}/file")
def get_xray_file(
    xray_id: uuid.UUID,
    _: User = Depends(CLINICAL_USERS),
    db: Session = Depends(get_db),
    storage: PrivateStorageService = Depends(get_storage_service),
) -> Response:
    content, media_type, filename = get_xray_display_bytes(db, storage=storage, xray_id=xray_id)
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Cache-Control": "private, no-store",
            "Content-Disposition": f'inline; filename="{filename}"',
        },
    )
