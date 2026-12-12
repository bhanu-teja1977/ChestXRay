"""Patient registration, search, update, and clinical history service."""

from __future__ import annotations

import math
import uuid

from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import ConflictError, NotFoundError
from app.db.models import Patient, Prediction, Report, User, XrayImage
from app.schemas.common import PaginatedResponse
from app.schemas.patient import PatientCreate, PatientResponse, PatientUpdate
from app.services.audit_service import record_audit_log


def create_patient(
    db: Session,
    *,
    payload: PatientCreate,
    current_user: User,
    ip_address: str | None = None,
) -> Patient:
    normalized_mrn = payload.mrn.strip().upper()
    existing = db.execute(select(Patient).where(Patient.mrn == normalized_mrn)).scalar_one_or_none()
    if existing is not None:
        raise ConflictError(f"Patient with MRN '{normalized_mrn}' already exists.")

    patient = Patient(
        mrn=normalized_mrn,
        full_name=payload.full_name.strip(),
        date_of_birth=payload.date_of_birth,
        sex=payload.sex,
        contact_phone=payload.contact_phone.strip() if payload.contact_phone else None,
        contact_email=payload.contact_email.lower() if payload.contact_email else None,
        clinical_notes=payload.clinical_notes.strip() if payload.clinical_notes else None,
        created_by_id=current_user.id,
    )
    db.add(patient)
    db.flush()
    record_audit_log(
        db,
        user_id=current_user.id,
        action="PATIENT_CREATED",
        resource_type="patient",
        resource_id=str(patient.id),
        ip_address=ip_address,
        details={"mrn": patient.mrn},
    )
    db.commit()
    db.refresh(patient)
    return patient


def list_patients(
    db: Session,
    *,
    query: str | None = None,
    page: int = 1,
    page_size: int = 20,
) -> PaginatedResponse[PatientResponse]:
    stmt = select(Patient)
    count_stmt = select(func.count(Patient.id))

    if query and query.strip():
        pattern = f"%{query.strip()}%"
        filter_expr = or_(Patient.full_name.ilike(pattern), Patient.mrn.ilike(pattern))
        stmt = stmt.where(filter_expr)
        count_stmt = count_stmt.where(filter_expr)

    total = int(db.execute(count_stmt).scalar_one())
    offset = (page - 1) * page_size
    rows = (
        db.execute(stmt.order_by(Patient.created_at.desc()).offset(offset).limit(page_size))
        .scalars()
        .all()
    )
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    return PaginatedResponse(
        items=[PatientResponse.model_validate(row) for row in rows],
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


def get_patient_or_404(db: Session, patient_id: uuid.UUID) -> Patient:
    patient = db.get(Patient, patient_id)
    if patient is None:
        raise NotFoundError("Patient record not found.")
    return patient


def update_patient(
    db: Session,
    *,
    patient_id: uuid.UUID,
    payload: PatientUpdate,
    current_user: User,
    ip_address: str | None = None,
) -> Patient:
    patient = get_patient_or_404(db, patient_id)
    updates = payload.model_dump(exclude_unset=True)
    changed_fields = []
    for field, value in updates.items():
        if isinstance(value, str):
            value = value.strip()
            if field == "contact_email":
                value = value.lower()
        setattr(patient, field, value)
        changed_fields.append(field)

    if changed_fields:
        record_audit_log(
            db,
            user_id=current_user.id,
            action="PATIENT_UPDATED",
            resource_type="patient",
            resource_id=str(patient.id),
            ip_address=ip_address,
            details={"fields": changed_fields},
        )
        db.commit()
        db.refresh(patient)
    return patient


def fetch_patient_history_records(
    db: Session,
    patient_id: uuid.UUID,
) -> tuple[Patient, list[XrayImage]]:
    patient = get_patient_or_404(db, patient_id)
    stmt = (
        select(XrayImage)
        .where(XrayImage.patient_id == patient.id)
        .options(
            selectinload(XrayImage.predictions).selectinload(Prediction.results),
            selectinload(XrayImage.predictions).selectinload(Prediction.explainability_artifacts),
            selectinload(XrayImage.predictions)
            .selectinload(Prediction.report)
            .selectinload(Report.reviews),
            selectinload(XrayImage.predictions)
            .selectinload(Prediction.report)
            .selectinload(Report.author),
        )
        .order_by(XrayImage.created_at.desc())
        .execution_options(populate_existing=True)
    )
    xrays = list(db.execute(stmt).scalars().all())
    return patient, xrays
