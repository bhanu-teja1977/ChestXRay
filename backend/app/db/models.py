"""SQLAlchemy 2.0 ORM models for the Chest X-ray Intelligence Platform."""

from __future__ import annotations

import enum
import uuid
from datetime import UTC, date, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utcnow() -> datetime:
    return datetime.now(UTC)


class UserRole(enum.StrEnum):
    ADMIN = "ADMIN"
    HEALTHCARE_PROFESSIONAL = "HEALTHCARE_PROFESSIONAL"


class PatientSex(enum.StrEnum):
    M = "M"
    F = "F"
    O = "O"  # noqa: E741
    U = "U"


class PredictionStatus(enum.StrEnum):
    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    UNAVAILABLE = "UNAVAILABLE"


class ReviewStatus(enum.StrEnum):
    DRAFT = "DRAFT"
    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReviewDecision(enum.StrEnum):
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False)
    hashed_password: Mapped[str] = mapped_column(String(255), nullable=False)
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, native_enum=False, length=40),
        nullable=False,
        default=UserRole.HEALTHCARE_PROFESSIONAL,
    )
    department: Mapped[str | None] = mapped_column(String(120), nullable=True)
    license_number: Mapped[str | None] = mapped_column(String(120), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    created_patients: Mapped[list[Patient]] = relationship(back_populates="created_by")
    uploaded_xrays: Mapped[list[XrayImage]] = relationship(back_populates="uploaded_by")
    requested_predictions: Mapped[list[Prediction]] = relationship(back_populates="requested_by")
    authored_reports: Mapped[list[Report]] = relationship(back_populates="author")
    reviews: Mapped[list[Review]] = relationship(back_populates="reviewer")
    audit_logs: Mapped[list[AuditLog]] = relationship(back_populates="user")


class RevokedToken(Base):
    __tablename__ = "revoked_tokens"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    jti: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    token_type: Mapped[str] = mapped_column(String(20), nullable=False)
    user_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True
    )
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    revoked_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)


class Patient(Base):
    __tablename__ = "patients"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    mrn: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    full_name: Mapped[str] = mapped_column(String(200), nullable=False, index=True)
    date_of_birth: Mapped[date] = mapped_column(Date, nullable=False)
    sex: Mapped[PatientSex] = mapped_column(
        Enum(PatientSex, native_enum=False, length=8),
        nullable=False,
        default=PatientSex.U,
    )
    contact_phone: Mapped[str | None] = mapped_column(String(40), nullable=True)
    contact_email: Mapped[str | None] = mapped_column(String(255), nullable=True)
    clinical_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_by_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    created_by: Mapped[User] = relationship(back_populates="created_patients")
    xray_images: Mapped[list[XrayImage]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(
        back_populates="patient", cascade="all, delete-orphan"
    )


class XrayImage(Base):
    __tablename__ = "xray_images"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    patient_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    uploaded_by_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    content_type: Mapped[str] = mapped_column(String(120), nullable=False)
    file_format: Mapped[str] = mapped_column(String(20), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    width: Mapped[int] = mapped_column(Integer, nullable=False)
    height: Mapped[int] = mapped_column(Integer, nullable=False)
    color_mode: Mapped[str] = mapped_column(String(32), nullable=False)
    modality: Mapped[str] = mapped_column(String(32), nullable=False, default="DX")
    view_position: Mapped[str | None] = mapped_column(String(32), nullable=True)
    clinical_indication: Mapped[str | None] = mapped_column(Text, nullable=True)
    study_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    validation_status: Mapped[str] = mapped_column(String(32), nullable=False, default="VALID")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)

    patient: Mapped[Patient] = relationship(back_populates="xray_images")
    uploaded_by: Mapped[User] = relationship(back_populates="uploaded_xrays")
    predictions: Mapped[list[Prediction]] = relationship(
        back_populates="xray_image", cascade="all, delete-orphan"
    )
    reports: Mapped[list[Report]] = relationship(back_populates="xray_image")


class Prediction(Base):
    __tablename__ = "predictions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    xray_image_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("xray_images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    patient_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    requested_by_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    status: Mapped[PredictionStatus] = mapped_column(
        Enum(PredictionStatus, native_enum=False, length=24),
        nullable=False,
        default=PredictionStatus.PENDING,
        index=True,
    )
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_version: Mapped[str] = mapped_column(String(120), nullable=False)
    runtime_mode: Mapped[str] = mapped_column(String(32), nullable=False, default="strict")
    is_mock_or_test_mode: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_trained_model: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    inference_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    summary_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    xray_image: Mapped[XrayImage] = relationship(back_populates="predictions")
    patient: Mapped[Patient] = relationship(back_populates="predictions")
    requested_by: Mapped[User] = relationship(back_populates="requested_predictions")
    results: Mapped[list[PredictionResult]] = relationship(
        back_populates="prediction",
        cascade="all, delete-orphan",
        order_by="PredictionResult.rank",
    )
    explainability_artifacts: Mapped[list[ExplainabilityArtifact]] = relationship(
        back_populates="prediction", cascade="all, delete-orphan"
    )
    report: Mapped[Report | None] = relationship(
        back_populates="prediction", uselist=False, cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_predictions_patient_created", "patient_id", "created_at"),
    )


class PredictionResult(Base):
    __tablename__ = "prediction_results"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    disease_label: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    probability: Mapped[float] = mapped_column(Float, nullable=False)
    threshold: Mapped[float] = mapped_column(Float, nullable=False)
    is_positive: Mapped[bool] = mapped_column(Boolean, nullable=False)
    rank: Mapped[int] = mapped_column(Integer, nullable=False)

    prediction: Mapped[Prediction] = relationship(back_populates="results")

    __table_args__ = (
        UniqueConstraint("prediction_id", "disease_label", name="uq_prediction_result_disease"),
    )


class ExplainabilityArtifact(Base):
    __tablename__ = "explainability_artifacts"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("predictions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    disease_label: Mapped[str] = mapped_column(String(120), nullable=False)
    method: Mapped[str] = mapped_column(String(64), nullable=False, default="Grad-CAM")
    target_layer: Mapped[str] = mapped_column(String(120), nullable=False)
    heatmap_storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    overlay_storage_key: Mapped[str] = mapped_column(String(512), unique=True, nullable=False)
    heatmap_width: Mapped[int] = mapped_column(Integer, nullable=False)
    heatmap_height: Mapped[int] = mapped_column(Integer, nullable=False)
    is_test_artifact: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    prediction: Mapped[Prediction] = relationship(back_populates="explainability_artifacts")

    __table_args__ = (
        UniqueConstraint(
            "prediction_id",
            "disease_label",
            "method",
            name="uq_explainability_prediction_disease_method",
        ),
    )


class Report(Base):
    __tablename__ = "reports"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    prediction_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("predictions.id", ondelete="CASCADE"), unique=True, nullable=False, index=True
    )
    patient_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("patients.id", ondelete="CASCADE"), nullable=False, index=True
    )
    xray_image_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("xray_images.id", ondelete="CASCADE"), nullable=False, index=True
    )
    author_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    model_name: Mapped[str] = mapped_column(String(120), nullable=False)
    model_version: Mapped[str] = mapped_column(String(120), nullable=False)
    is_ai_generated_draft: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_test_artifact: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    ai_draft_impression: Mapped[str] = mapped_column(Text, nullable=False)
    predicted_findings_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    explainability_refs_json: Mapped[list[dict[str, Any]]] = mapped_column(JSON, nullable=False, default=list)
    professional_observations: Mapped[str] = mapped_column(Text, nullable=False, default="")
    review_status: Mapped[ReviewStatus] = mapped_column(
        Enum(ReviewStatus, native_enum=False, length=24),
        nullable=False,
        default=ReviewStatus.PENDING_REVIEW,
        index=True,
    )
    disclaimer: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow
    )

    prediction: Mapped[Prediction] = relationship(back_populates="report")
    patient: Mapped[Patient] = relationship(back_populates="reports")
    xray_image: Mapped[XrayImage] = relationship(back_populates="reports")
    author: Mapped[User] = relationship(back_populates="authored_reports")
    reviews: Mapped[list[Review]] = relationship(
        back_populates="report",
        cascade="all, delete-orphan",
        order_by="Review.reviewed_at.desc()",
    )


class Review(Base):
    __tablename__ = "reviews"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    report_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("reports.id", ondelete="CASCADE"), nullable=False, index=True
    )
    reviewer_id: Mapped[uuid.UUID] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="RESTRICT"), nullable=False, index=True
    )
    decision: Mapped[ReviewDecision] = mapped_column(
        Enum(ReviewDecision, native_enum=False, length=24),
        nullable=False,
    )
    comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    reviewed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow)

    report: Mapped[Report] = relationship(back_populates="reviews")
    reviewer: Mapped[User] = relationship(back_populates="reviews")


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True
    )
    action: Mapped[str] = mapped_column(String(120), nullable=False, index=True)
    resource_type: Mapped[str] = mapped_column(String(80), nullable=False)
    resource_id: Mapped[str | None] = mapped_column(String(120), nullable=True)
    ip_address: Mapped[str | None] = mapped_column(String(64), nullable=True)
    details_json: Mapped[dict[str, Any]] = mapped_column(JSON, nullable=False, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utcnow, index=True)

    user: Mapped[User | None] = relationship(back_populates="audit_logs")

    __table_args__ = (
        Index("ix_audit_logs_resource", "resource_type", "resource_id"),
    )
