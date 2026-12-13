"""Dashboard aggregate queries and recent activity feed backed by PostgreSQL."""

from __future__ import annotations

from sqlalchemy import case, func, select
from sqlalchemy.orm import Session, selectinload

from app.db.models import (
    AuditLog,
    Patient,
    Prediction,
    PredictionResult,
    PredictionStatus,
    Report,
    ReviewStatus,
    XrayImage,
)
from app.ml.checkpoint_loader import ModelRuntimeStatus, infer_architecture_from_metadata
from app.ml.constants import CHEXPERT_LABELS
from app.ml.inference_service import InferenceEngine
from app.schemas.dashboard import (
    ActivityLogItem,
    DashboardSummaryResponse,
    DiseaseDistributionItem,
    ModelUsageItem,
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
        parameter_count=status.parameter_count,
        best_epoch=status.best_epoch,
        best_dev_loss=status.best_dev_loss,
        validation_metrics=status.validation_metrics,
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
    completed_predictions = int(
        db.execute(
            select(func.count(Prediction.id)).where(
                Prediction.status == PredictionStatus.COMPLETED
            )
        ).scalar_one()
    )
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

    # Live database-backed disease prediction distribution (strictly separated from research benchmarks)
    dist_rows = db.execute(
        select(
            PredictionResult.disease_label,
            func.count(PredictionResult.id).label("total_cnt"),
            func.coalesce(
                func.sum(case((PredictionResult.is_positive.is_(True), 1), else_=0)),
                0,
            ).label("pos_cnt"),
            func.coalesce(func.avg(PredictionResult.probability), 0.0).label("avg_prob"),
        )
        .join(Prediction, PredictionResult.prediction_id == Prediction.id)
        .where(Prediction.status == PredictionStatus.COMPLETED)
        .group_by(PredictionResult.disease_label)
    ).all()

    dist_by_label = {
        str(row.disease_label): (
            int(row.total_cnt),
            int(row.pos_cnt),
            float(row.avg_prob),
        )
        for row in dist_rows
    }
    disease_distribution: list[DiseaseDistributionItem] = []
    ordered_labels = list(CHEXPERT_LABELS) + [
        lbl for lbl in dist_by_label if lbl not in CHEXPERT_LABELS
    ]
    for label in ordered_labels:
        total_cnt, pos_cnt, avg_prob = dist_by_label.get(label, (0, 0, 0.0))
        neg_cnt = max(0, total_cnt - pos_cnt)
        pos_rate = round(pos_cnt / total_cnt, 4) if total_cnt > 0 else 0.0
        disease_distribution.append(
            DiseaseDistributionItem(
                disease_label=label,
                total_evaluated=total_cnt,
                positive_count=pos_cnt,
                negative_count=neg_cnt,
                positive_rate=pos_rate,
                mean_confidence=round(avg_prob, 4) if total_cnt > 0 else 0.0,
            )
        )

    usage_rows = db.execute(
        select(
            Prediction.model_name,
            Prediction.model_version,
            func.count(Prediction.id).label("pred_cnt"),
            func.coalesce(
                func.sum(case((Prediction.is_trained_model.is_(True), 1), else_=0)),
                0,
            ).label("trained_cnt"),
            func.avg(Prediction.inference_time_ms).label("avg_ms"),
        )
        .where(Prediction.status == PredictionStatus.COMPLETED)
        .group_by(Prediction.model_name, Prediction.model_version)
    ).all()

    usage_by_arch: dict[str, dict[str, float | int | str]] = {}
    for row in usage_rows:
        arch = infer_architecture_from_metadata(str(row.model_name), str(row.model_version))
        bucket = usage_by_arch.setdefault(
            arch,
            {
                "model_name": str(row.model_name),
                "prediction_count": 0,
                "trained_prediction_count": 0,
                "weighted_ms_sum": 0.0,
                "ms_count": 0,
            },
        )
        cnt = int(row.pred_cnt)
        bucket["prediction_count"] = int(bucket["prediction_count"]) + cnt
        bucket["trained_prediction_count"] = int(bucket["trained_prediction_count"]) + int(
            row.trained_cnt
        )
        if row.avg_ms is not None:
            bucket["weighted_ms_sum"] = float(bucket["weighted_ms_sum"]) + float(row.avg_ms) * cnt
            bucket["ms_count"] = int(bucket["ms_count"]) + cnt

    model_usage = [
        ModelUsageItem(
            architecture=arch,
            model_name=str(vals["model_name"]),
            prediction_count=int(vals["prediction_count"]),
            trained_prediction_count=int(vals["trained_prediction_count"]),
            mean_inference_time_ms=(
                round(float(vals["weighted_ms_sum"]) / int(vals["ms_count"]), 2)
                if int(vals["ms_count"]) > 0
                else None
            ),
        )
        for arch, vals in usage_by_arch.items()
    ]

    return DashboardSummaryResponse(
        total_patients=total_patients,
        total_xray_images=total_xray_images,
        total_analyzed_images=total_analyzed_images,
        total_predictions=total_predictions,
        completed_predictions=completed_predictions,
        pending_reports=pending_reports,
        approved_reports=approved_reports,
        rejected_reports=rejected_reports,
        primary_model_status=_to_model_status_schema(inference_engine.get_primary_status()),
        comparison_model_status=_to_model_status_schema(
            inference_engine.get_comparison_status()
        ),
        recent_predictions=recent_preds,
        recent_activity=recent_activity,
        disease_distribution=disease_distribution,
        model_usage=model_usage,
    )
