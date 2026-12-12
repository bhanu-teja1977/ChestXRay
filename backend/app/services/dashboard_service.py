"""Dashboard aggregate queries and recent activity feed backed by PostgreSQL."""

from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    AuditLog,
    Patient,
    Prediction,
    PredictionStatus,
    Report,
    ReviewStatus,
    XrayImage,
)
from app.ml.checkpoint_loader import ModelRuntimeStatus
from app.ml.inference_service import InferenceEngine
from app.schemas.dashboard import (
    ActivityLogItem,
    DashboardSummaryResponse,
    RecentPredictionSummary,
)
from app.schemas.prediction import ModelStatusResponse


def _to_model_status_schema(status: ModelRuntimeStatus) -> ModelStatusResponse:
    return ModelStatusResponse(
        model_name=status.model_name,
        architecture=status.architecture,
        model_version=status.model_version,
        runtime_mode=status.runtime_mode,
        inference_available=status.inference_available,
        is_trained=status.is_trained,
        is_mock_or_test_mode=status.is_mock_or_test_mode,
        pretrained_backbone_only=status.pretrained_backbone_only,
        checkpoint_exists=status.checkpoint_exists,
        training_dataset=status.training_dataset,
        status_code=status.status_code,
        message=status.message,
        instructions=status.instructions,
        labels=status.labels,
        thresholds=status.thresholds,
    )


def get_recent_predictions(db: Session, limit: int = 10) -> list[RecentPredictionSummary]:
    stmt = (
        select(Prediction)
        .options(
            selectinload(Prediction.patient),
            selectinload(Prediction.results),
            selectinload(Prediction.report),
        )
        .order_by(Prediction.created_at.desc())
        .limit(limit)
    )
    rows = list(db.execute(stmt).scalars().all())
    summaries: list[RecentPredictionSummary] = []
    for pred in rows:
        ordered = sorted(pred.results, key=lambda r: r.rank)
        top = ordered[0] if ordered else None
        positives = [r.disease_label for r in ordered if r.is_positive]
        summaries.append(
            RecentPredictionSummary(
                prediction_id=pred.id,
                patient_id=pred.patient_id,
                patient_name=pred.patient.full_name,
                patient_mrn=pred.patient.mrn,
                xray_image_id=pred.xray_image_id,
                status=pred.status,
                model_name=pred.model_name,
                model_version=pred.model_version,
                is_mock_or_test_mode=pred.is_mock_or_test_mode,
                top_disease=top.disease_label if top else None,
                top_probability=top.probability if top else None,
                positive_labels=positives,
                report_id=pred.report.id if pred.report else None,
                report_review_status=pred.report.review_status if pred.report else None,
                created_at=pred.created_at,
            )
        )
    return summaries


def get_dashboard_summary(
    db: Session,
    inference_engine: InferenceEngine,
) -> DashboardSummaryResponse:
    total_patients = int(db.execute(select(func.count(Patient.id))).scalar_one())
    total_xray_images = int(db.execute(select(func.count(XrayImage.id))).scalar_one())
    total_analyzed_images = int(
        db.execute(
            select(func.count(func.distinct(Prediction.xray_image_id))).where(
                Prediction.status == PredictionStatus.COMPLETED
            )
        ).scalar_one()
    )
    total_predictions = int(db.execute(select(func.count(Prediction.id))).scalar_one())
    pending_reports = int(
        db.execute(
            select(func.count(Report.id)).where(
                Report.review_status.in_([ReviewStatus.DRAFT, ReviewStatus.PENDING_REVIEW])
            )
        ).scalar_one()
    )
    approved_reports = int(
        db.execute(
            select(func.count(Report.id)).where(Report.review_status == ReviewStatus.APPROVED)
        ).scalar_one()
    )
    rejected_reports = int(
        db.execute(
            select(func.count(Report.id)).where(Report.review_status == ReviewStatus.REJECTED)
        ).scalar_one()
    )

    recent_preds = get_recent_predictions(db, limit=8)
    logs_stmt = (
        select(AuditLog)
        .options(selectinload(AuditLog.user))
        .order_by(AuditLog.created_at.desc())
        .limit(12)
    )
    logs = list(db.execute(logs_stmt).scalars().all())
    recent_activity = [
        ActivityLogItem(
            id=log.id,
            action=log.action,
            resource_type=log.resource_type,
            resource_id=log.resource_id,
            actor_name=log.user.full_name if log.user else None,
            actor_email=log.user.email if log.user else None,
            details=dict(log.details_json or {}),
            created_at=log.created_at,
        )
        for log in logs
    ]

    return DashboardSummaryResponse(
        total_patients=total_patients,
        total_xray_images=total_xray_images,
        total_analyzed_images=total_analyzed_images,
        total_predictions=total_predictions,
        pending_reports=pending_reports,
        approved_reports=approved_reports,
        rejected_reports=rejected_reports,
        primary_model_status=_to_model_status_schema(inference_engine.get_primary_status()),
        comparison_model_status=_to_model_status_schema(
            inference_engine.get_comparison_status()
        ),
        recent_predictions=recent_preds,
        recent_activity=recent_activity,
    )
