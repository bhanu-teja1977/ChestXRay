"""Structured AI-assisted clinical report generation, editing, and review service."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import select
from sqlalchemy.orm import Session, selectinload

from app.core.exceptions import ConflictError, NotFoundError, ValidationError
from app.db.models import (
    ExplainabilityArtifact,
    Prediction,
    PredictionStatus,
    Report,
    Review,
    ReviewDecision,
    ReviewStatus,
    User,
)
from app.ml.constants import AI_CLINICAL_DISCLAIMER, INTEGRATION_TEST_WARNING
from app.schemas.report import (
    ReportCreateRequest,
    ReportExaminationDetails,
    ReportPatientReference,
    ReportResponse,
    ReportReviewRequest,
    ReportUpdateRequest,
    ReviewItemResponse,
)
from app.services.audit_service import record_audit_log


def serialize_report(report: Report, api_prefix: str = "/api/v1") -> ReportResponse:
    patient = report.patient
    xray = report.xray_image
    author = report.author
    reviews = [
        ReviewItemResponse(
            id=rev.id,
            report_id=rev.report_id,
            reviewer_id=rev.reviewer_id,
            reviewer_name=rev.reviewer.full_name,
            reviewer_email=rev.reviewer.email,
            decision=rev.decision,
            comments=rev.comments,
            reviewed_at=rev.reviewed_at,
        )
        for rev in sorted(report.reviews, key=lambda r: r.reviewed_at, reverse=True)
    ]

    return ReportResponse(
        id=report.id,
        prediction_id=report.prediction_id,
        patient_id=report.patient_id,
        xray_image_id=report.xray_image_id,
        author_id=report.author_id,
        author_name=author.full_name,
        title=report.title,
        model_name=report.model_name,
        model_version=report.model_version,
        is_ai_generated_draft=report.is_ai_generated_draft,
        is_test_artifact=report.is_test_artifact,
        ai_draft_impression=report.ai_draft_impression,
        predicted_findings=list(report.predicted_findings_json or []),
        explainability_references=list(report.explainability_refs_json or []),
        professional_observations=report.professional_observations,
        review_status=report.review_status,
        disclaimer=report.disclaimer,
        patient_reference=ReportPatientReference(
            id=patient.id,
            mrn=patient.mrn,
            full_name=patient.full_name,
            date_of_birth=patient.date_of_birth.isoformat(),
            sex=patient.sex.value,
        ),
        examination_details=ReportExaminationDetails(
            xray_image_id=xray.id,
            original_filename=xray.original_filename,
            modality=xray.modality,
            view_position=xray.view_position,
            study_date=xray.study_date.isoformat() if xray.study_date else None,
            clinical_indication=xray.clinical_indication,
            width=xray.width,
            height=xray.height,
            image_url=f"{api_prefix}/xrays/{xray.id}/file",
        ),
        reviews=reviews,
        created_at=report.created_at,
        updated_at=report.updated_at,
    )


def get_report_or_404(db: Session, report_id: uuid.UUID) -> Report:
    stmt = (
        select(Report)
        .where(Report.id == report_id)
        .options(
            selectinload(Report.patient),
            selectinload(Report.xray_image),
            selectinload(Report.author),
            selectinload(Report.reviews).selectinload(Review.reviewer),
        )
        .execution_options(populate_existing=True)
    )
    report = db.execute(stmt).scalar_one_or_none()
    if report is None:
        raise NotFoundError("Report record not found.")
    return report


def _build_template_draft_impression(prediction: Prediction) -> str:
    sorted_results = sorted(prediction.results, key=lambda r: r.rank)
    positives = [r for r in sorted_results if r.is_positive]
    prefix = (
        "CONTROLLED INTEGRATION TEST DRAFT (NON-CLINICAL TEST DOUBLE)"
        if prediction.is_mock_or_test_mode
        else "AI-GENERATED DRAFT IMPRESSION — PENDING CLINICAL REVIEW"
    )
    if positives:
        findings_desc = "; ".join(
            f"{r.disease_label}: p={r.probability:.3f} (threshold {r.threshold:.2f})"
            for r in positives
        )
        body = (
            f"Model {prediction.model_name} ({prediction.model_version}) detected probabilities "
            f"at or above configured thresholds for: {findings_desc}. "
            "Correlate carefully with chest radiograph visual inspection and patient history."
        )
    else:
        top = sorted_results[0] if sorted_results else None
        top_text = (
            f"Highest probability score observed was {top.disease_label} (p={top.probability:.3f})."
            if top
            else "No scored classes recorded."
        )
        body = (
            f"Model {prediction.model_name} ({prediction.model_version}) recorded no labels "
            f"above configured classification thresholds. {top_text} "
            "Absence of threshold-exceeding model activations does not exclude radiographic abnormality."
        )
    return f"{prefix}\n\n{body}"


def create_report_for_prediction(
    db: Session,
    *,
    prediction_id: uuid.UUID,
    payload: ReportCreateRequest | None,
    current_user: User,
    ip_address: str | None = None,
) -> Report:
    stmt = (
        select(Prediction)
        .where(Prediction.id == prediction_id)
        .options(
            selectinload(Prediction.patient),
            selectinload(Prediction.xray_image),
            selectinload(Prediction.results),
            selectinload(Prediction.explainability_artifacts),
        )
        .execution_options(populate_existing=True)
    )
    prediction = db.execute(stmt).scalar_one_or_none()
    if prediction is None:
        raise NotFoundError("Prediction record not found.")
    if prediction.status != PredictionStatus.COMPLETED:
        raise ValidationError("Reports can only be generated from completed predictions.")

    existing = db.execute(
        select(Report).where(Report.prediction_id == prediction.id)
    ).scalar_one_or_none()
    if existing is not None:
        return get_report_or_404(db, existing.id)

    sorted_results = sorted(prediction.results, key=lambda r: r.rank)
    findings_json = [
        {
            "disease_label": r.disease_label,
            "probability": r.probability,
            "threshold": r.threshold,
            "is_positive": r.is_positive,
            "rank": r.rank,
        }
        for r in sorted_results
    ]
    explain_refs = [
        {
            "artifact_id": str(art.id),
            "disease_label": art.disease_label,
            "method": art.method,
            "target_layer": art.target_layer,
            "is_test_artifact": art.is_test_artifact,
            "heatmap_image_url": f"/api/v1/explanations/artifacts/{art.id}/file?variant=heatmap",
            "overlay_image_url": f"/api/v1/explanations/artifacts/{art.id}/file?variant=overlay",
        }
        for art in sorted(
            prediction.explainability_artifacts,
            key=lambda a: a.created_at,
            reverse=True,
        )
    ]

    disclaimer = (
        f"{INTEGRATION_TEST_WARNING} {AI_CLINICAL_DISCLAIMER}"
        if prediction.is_mock_or_test_mode
        else AI_CLINICAL_DISCLAIMER
    )
    default_title = (
        f"AI-Assisted Chest X-ray Decision Support Report — {prediction.patient.full_name} "
        f"({prediction.patient.mrn})"
    )
    title = payload.title.strip() if (payload and payload.title) else default_title

    report = Report(
        prediction_id=prediction.id,
        patient_id=prediction.patient_id,
        xray_image_id=prediction.xray_image_id,
        author_id=current_user.id,
        title=title[:255],
        model_name=prediction.model_name,
        model_version=prediction.model_version,
        is_ai_generated_draft=True,
        is_test_artifact=prediction.is_mock_or_test_mode,
        ai_draft_impression=_build_template_draft_impression(prediction),
        predicted_findings_json=findings_json,
        explainability_refs_json=explain_refs,
        professional_observations="",
        review_status=ReviewStatus.PENDING_REVIEW,
        disclaimer=disclaimer,
    )
    db.add(report)
    db.flush()
    record_audit_log(
        db,
        user_id=current_user.id,
        action="REPORT_GENERATED",
        resource_type="report",
        resource_id=str(report.id),
        ip_address=ip_address,
        details={
            "prediction_id": str(prediction.id),
            "is_test_artifact": prediction.is_mock_or_test_mode,
        },
    )
    db.commit()
    return get_report_or_404(db, report.id)


def update_report(
    db: Session,
    *,
    report_id: uuid.UUID,
    payload: ReportUpdateRequest,
    current_user: User,
    ip_address: str | None = None,
) -> Report:
    report = get_report_or_404(db, report_id)
    if report.review_status == ReviewStatus.APPROVED:
        raise ConflictError("Approved reports are locked and cannot be edited.")

    # Refresh explainability references if new Grad-CAM artifacts were created after report draft
    artifacts = list(
        db.execute(
            select(ExplainabilityArtifact)
            .where(ExplainabilityArtifact.prediction_id == report.prediction_id)
            .order_by(ExplainabilityArtifact.created_at.desc())
        )
        .scalars()
        .all()
    )
    report.explainability_refs_json = [
        {
            "artifact_id": str(art.id),
            "disease_label": art.disease_label,
            "method": art.method,
            "target_layer": art.target_layer,
            "is_test_artifact": art.is_test_artifact,
            "heatmap_image_url": f"/api/v1/explanations/artifacts/{art.id}/file?variant=heatmap",
            "overlay_image_url": f"/api/v1/explanations/artifacts/{art.id}/file?variant=overlay",
        }
        for art in artifacts
    ]

    if payload.title is not None:
        report.title = payload.title.strip()
    report.professional_observations = payload.professional_observations.strip()
    report.updated_at = datetime.now(UTC)

    record_audit_log(
        db,
        user_id=current_user.id,
        action="REPORT_UPDATED",
        resource_type="report",
        resource_id=str(report.id),
        ip_address=ip_address,
    )
    db.commit()
    return get_report_or_404(db, report.id)


def review_report(
    db: Session,
    *,
    report_id: uuid.UUID,
    payload: ReportReviewRequest,
    current_user: User,
    ip_address: str | None = None,
) -> Report:
    report = get_report_or_404(db, report_id)
    review_ts = datetime.now(UTC)
    review = Review(
        report_id=report.id,
        reviewer_id=current_user.id,
        decision=payload.decision,
        comments=payload.comments.strip() if payload.comments else None,
        reviewed_at=review_ts,
    )
    db.add(review)

    report.review_status = (
        ReviewStatus.APPROVED
        if payload.decision == ReviewDecision.APPROVED
        else ReviewStatus.REJECTED
    )
    report.is_ai_generated_draft = False
    report.updated_at = review_ts

    record_audit_log(
        db,
        user_id=current_user.id,
        action=f"REPORT_{payload.decision.value}",
        resource_type="report",
        resource_id=str(report.id),
        ip_address=ip_address,
        details={"decision": payload.decision.value},
    )
    db.commit()
    return get_report_or_404(db, report.id)
