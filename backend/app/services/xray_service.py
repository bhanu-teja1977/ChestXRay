"""X-ray upload, retrieval, and authenticated media streaming service."""

from __future__ import annotations

import uuid
from datetime import date
from io import BytesIO
from pathlib import Path

from sqlalchemy.orm import Session

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.db.models import User, XrayImage
from app.ml.preprocessing import decode_xray_to_rgb
from app.schemas.xray import XrayImageResponse
from app.services.audit_service import record_audit_log
from app.services.image_validation import validate_uploaded_xray
from app.services.patient_service import get_patient_or_404
from app.services.storage_service import PrivateStorageService


def serialize_xray_image(xray: XrayImage, api_prefix: str = "/api/v1") -> XrayImageResponse:
    return XrayImageResponse(
        id=xray.id,
        patient_id=xray.patient_id,
        uploaded_by_id=xray.uploaded_by_id,
        original_filename=xray.original_filename,
        content_type=xray.content_type,
        file_format=xray.file_format,
        file_size_bytes=xray.file_size_bytes,
        sha256_checksum=xray.sha256_checksum,
        width=xray.width,
        height=xray.height,
        color_mode=xray.color_mode,
        modality=xray.modality,
        view_position=xray.view_position,
        clinical_indication=xray.clinical_indication,
        study_date=xray.study_date,
        validation_status=xray.validation_status,
        image_url=f"{api_prefix}/xrays/{xray.id}/file",
        created_at=xray.created_at,
    )


def upload_xray_image(
    db: Session,
    *,
    storage: PrivateStorageService,
    settings: Settings,
    patient_id: uuid.UUID,
    raw_bytes: bytes,
    original_filename: str,
    view_position: str | None,
    clinical_indication: str | None,
    study_date: date | None,
    current_user: User,
    ip_address: str | None = None,
) -> XrayImage:
    patient = get_patient_or_404(db, patient_id)
    safe_name = Path(original_filename or "xray.png").name[:255]

    validated = validate_uploaded_xray(
        raw_bytes=raw_bytes,
        filename=safe_name,
        max_size_bytes=settings.MAX_UPLOAD_SIZE_BYTES,
        requested_view_position=view_position,
    )

    xray_id = uuid.uuid4()
    storage_key = f"xrays/{patient.id}/{xray_id}{validated.file_extension}"
    storage.save_bytes(storage_key, raw_bytes)

    record = XrayImage(
        id=xray_id,
        patient_id=patient.id,
        uploaded_by_id=current_user.id,
        original_filename=safe_name,
        storage_key=storage_key,
        content_type=validated.content_type,
        file_format=validated.file_format,
        file_size_bytes=validated.file_size_bytes,
        sha256_checksum=validated.sha256_checksum,
        width=validated.width,
        height=validated.height,
        color_mode=validated.color_mode,
        modality=validated.modality,
        view_position=validated.view_position,
        clinical_indication=clinical_indication.strip() if clinical_indication else None,
        study_date=study_date,
        validation_status="VALID",
    )
    db.add(record)
    db.flush()
    record_audit_log(
        db,
        user_id=current_user.id,
        action="XRAY_UPLOADED",
        resource_type="xray_image",
        resource_id=str(record.id),
        ip_address=ip_address,
        details={
            "patient_id": str(patient.id),
            "file_format": validated.file_format,
            "size_bytes": validated.file_size_bytes,
        },
    )
    db.commit()
    db.refresh(record)
    return record


def get_xray_or_404(db: Session, xray_id: uuid.UUID) -> XrayImage:
    xray = db.get(XrayImage, xray_id)
    if xray is None:
        raise NotFoundError("X-ray image record not found.")
    return xray


def get_xray_display_bytes(
    db: Session,
    *,
    storage: PrivateStorageService,
    xray_id: uuid.UUID,
) -> tuple[bytes, str, str]:
    """Return `(bytes, content_type, filename)` for authenticated browser viewing."""
    xray = get_xray_or_404(db, xray_id)
    raw = storage.read_bytes(xray.storage_key)
    if xray.file_format == "DICOM":
        rgb, _ = decode_xray_to_rgb(raw, "DICOM")
        buf = BytesIO()
        rgb.save(buf, format="PNG")
        return buf.getvalue(), "image/png", f"{Path(xray.original_filename).stem}.png"
    return raw, xray.content_type, xray.original_filename
