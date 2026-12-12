"""Unit tests for structured report template generation and review state transitions."""

from __future__ import annotations

from app.core.config import Settings
from app.db.models import Patient, PatientSex, ReviewDecision, ReviewStatus, User
from app.ml.inference_service import InferenceEngine
from app.schemas.patient import PatientCreate
from app.schemas.report import ReportReviewRequest, ReportUpdateRequest
from app.services.patient_service import create_patient
from app.services.prediction_service import create_prediction
from app.services.report_service import (
    create_report_for_prediction,
    review_report,
    serialize_report,
    update_report,
)
from app.services.storage_service import PrivateStorageService
from app.services.xray_service import upload_xray_image
from sqlalchemy.orm import Session
from tests.fixtures.synthetic_images import make_synthetic_png_bytes


def test_report_generation_editing_and_review_states(
    db_session: Session,
    clinician_account: tuple[User, str],
    test_storage: PrivateStorageService,
    test_settings: Settings,
) -> None:
    user, _ = clinician_account
    patient: Patient = create_patient(
        db_session,
        payload=PatientCreate(
            mrn="SYN-REP-01",
            full_name="Report Template Test",
            date_of_birth="1980-03-14",
            sex=PatientSex.F,
        ),
        current_user=user,
    )
    xray = upload_xray_image(
        db_session,
        storage=test_storage,
        settings=test_settings,
        patient_id=patient.id,
        raw_bytes=make_synthetic_png_bytes(),
        original_filename="phantom.png",
        view_position="PA",
        clinical_indication="Unit test indication",
        study_date=None,
        current_user=user,
    )
    engine = InferenceEngine(test_settings)
    pred = create_prediction(
        db_session,
        xray_image_id=xray.id,
        storage=test_storage,
        inference_engine=engine,
        settings=test_settings,
        current_user=user,
    )
    report = create_report_for_prediction(
        db_session, prediction_id=pred.id, payload=None, current_user=user
    )
    serialized = serialize_report(report)
    assert serialized.is_ai_generated_draft is True
    assert serialized.review_status == ReviewStatus.PENDING_REVIEW
    assert serialized.patient_reference.mrn == "SYN-REP-01"
    assert serialized.model_version == "densenet121-test-double-v1"
    assert len(serialized.predicted_findings) == 14

    updated = update_report(
        db_session,
        report_id=report.id,
        payload=ReportUpdateRequest(professional_observations="Observed synthetic phantom lines."),
        current_user=user,
    )
    assert updated.professional_observations == "Observed synthetic phantom lines."

    reviewed = review_report(
        db_session,
        report_id=report.id,
        payload=ReportReviewRequest(
            decision=ReviewDecision.APPROVED,
            comments="Verified draft structure.",
        ),
        current_user=user,
    )
    assert reviewed.review_status == ReviewStatus.APPROVED
    assert reviewed.is_ai_generated_draft is False
    assert len(reviewed.reviews) == 1
    assert reviewed.reviews[0].reviewer_id == user.id
