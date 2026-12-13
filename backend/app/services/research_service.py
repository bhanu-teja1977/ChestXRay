"""Service reading verified evaluation, dataset, bootstrap, and plot artifacts safely."""

from __future__ import annotations

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from app.core.config import PROJECT_ROOT
from app.core.exceptions import DomainError, NotFoundError
from app.ml.constants import AI_CLINICAL_DISCLAIMER, CHEXPERT_LABELS
from app.schemas.research import (
    BootstrapAggregateRow,
    BootstrapPerDiseaseRow,
    ClassImbalanceRow,
    DatasetSplitCounts,
    EvaluatedModelSummary,
    ManuscriptInfo,
    OverallEvalMetrics,
    PairedBootstrapSummary,
    PerClassEvalMetric,
    ResearchPlotItem,
    ResearchSummaryResponse,
    SplitEvaluationSummary,
    TrainingEpochMetric,
)

ALLOWLISTED_RESEARCH_PLOTS: dict[str, dict[str, str]] = {
    "densenet_training_history": {
        "rel_path": "plots/densenet121_training_history.png",
        "title": "DenseNet-121 Training & Development Curves",
        "description": "DenseNet-121 epoch-by-epoch masked BCE loss and development macro AUROC (epochs 1-4).",
        "model_scope": "densenet121",
    },
    "densenet_roc_curves": {
        "rel_path": "plots/densenet121_roc_curves.png",
        "title": "DenseNet-121 Official Validation ROC Curves",
        "description": "CPU FP32 Receiver Operating Characteristic curves across evaluated CheXpert labels.",
        "model_scope": "densenet121",
    },
    "densenet_pr_curves": {
        "rel_path": "plots/densenet121_pr_curves.png",
        "title": "DenseNet-121 Official Validation Precision-Recall Curves",
        "description": "Precision-Recall curves across CheXpert labels highlighting class imbalance sensitivity.",
        "model_scope": "densenet121",
    },
    "densenet_confusion_matrices_dev": {
        "rel_path": "plots/densenet121_confusion_matrices.png",
        "title": "DenseNet-121 Development Split Confusion Matrices",
        "description": "Per-class TP/FP/TN/FN confusion counts on 38,132 development radiographs.",
        "model_scope": "densenet121",
    },
    "densenet_confusion_matrices_official": {
        "rel_path": "plots/densenet121_confusion_matrices_official.png",
        "title": "DenseNet-121 Official Validation Confusion Matrices",
        "description": "Per-class TP/FP/TN/FN confusion counts on 202 official validation radiographs.",
        "model_scope": "densenet121",
    },
    "swin_training_loss": {
        "rel_path": "plots/swin_t_training_validation_loss.png",
        "title": "Swin-Tiny Training & Development Loss",
        "description": "Swin-Tiny epoch-by-epoch masked BCE training and development loss (epochs 1-8).",
        "model_scope": "swin_t",
    },
    "swin_learning_rate": {
        "rel_path": "plots/swin_t_learning_rate_curve.png",
        "title": "Swin-Tiny Learning Rate Schedule",
        "description": "Learning rate trajectory (`5e-5` initial LR) during 8-epoch Swin-Tiny training.",
        "model_scope": "swin_t",
    },
}


class ResearchArtifactsUnavailableError(DomainError):
    """Raised when required verified research evaluation artifacts are missing or corrupt."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message=message,
            status_code=503,
            error_code="RESEARCH_ARTIFACTS_UNAVAILABLE",
        )


@lru_cache(maxsize=8)
def _cached_sha256(file_path_str: str, mtime_ns: int, size_bytes: int) -> str:
    del mtime_ns, size_bytes
    digest = hashlib.sha256()
    with Path(file_path_str).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _verify_checkpoint_provenance(
    project_root: Path,
    ckpt_rel_path: str,
    expected_sha256: str,
) -> bool:
    ckpt_path = project_root / ckpt_rel_path
    if not ckpt_path.is_file():
        return False
    stat = ckpt_path.stat()
    actual_sha = _cached_sha256(str(ckpt_path), stat.st_mtime_ns, stat.st_size)
    return actual_sha == expected_sha256.upper()


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ResearchArtifactsUnavailableError(
            f"Required verified research artifact is missing: {path.name}."
        )
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ResearchArtifactsUnavailableError(
            f"Failed to parse verified research artifact '{path.name}'."
        ) from exc
    if not isinstance(data, dict):
        raise ResearchArtifactsUnavailableError(
            f"Unexpected structure in verified research artifact '{path.name}'."
        )
    return data


def _opt_float(raw: str | float | int | None) -> float | None:
    if raw is None:
        return None
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped or stripped.upper() == "N/A":
            return None
        return float(stripped)
    return float(raw)


def _parse_split_eval(split_name: str, raw: dict[str, Any]) -> SplitEvaluationSummary:
    overall_raw = raw["overall"]
    latency_raw = raw.get("inference_latency_ms") or {}
    per_class = [
        PerClassEvalMetric(
            disease_label=str(row["disease_label"]),
            threshold=float(row["threshold"]),
            auroc=float(row["auroc"]) if row.get("auroc") is not None else None,
            average_precision=(
                float(row["average_precision"])
                if row.get("average_precision") is not None
                else None
            ),
            precision=float(row["precision"]),
            recall_sensitivity=float(row["recall_sensitivity"]),
            specificity=float(row["specificity"]),
            f1_score=float(row["f1_score"]),
            accuracy=float(row["accuracy"]),
            support_positive=int(row["support_positive"]),
            support_negative=int(row["support_negative"]),
            support_uncertain=int(row["support_uncertain"]),
            prevalence_known=float(row["prevalence_known"]),
            tp=int(row["confusion_matrix"]["tp"]),
            fp=int(row["confusion_matrix"]["fp"]),
            tn=int(row["confusion_matrix"]["tn"]),
            fn=int(row["confusion_matrix"]["fn"]),
        )
        for row in raw["per_class"]
    ]
    return SplitEvaluationSummary(
        split_name=split_name,
        num_samples=int(raw["num_samples"]),
        total_known_labels=int(raw["total_known_labels"]),
        total_uncertain_labels=int(raw["total_uncertain_labels"]),
        unavailable_roc_classes=[str(lbl) for lbl in raw.get("unavailable_roc_classes", [])],
        mean_latency_ms=_opt_float(latency_raw.get("mean_ms")),
        median_latency_ms=_opt_float(latency_raw.get("median_ms")),
        p95_latency_ms=_opt_float(latency_raw.get("p95_ms")),
        single_sample_latency_ms=_opt_float(raw.get("single_sample_latency_ms")),
        overall=OverallEvalMetrics(
            macro_roc_auc=_opt_float(overall_raw.get("macro_roc_auc")),
            micro_roc_auc=_opt_float(overall_raw.get("micro_roc_auc")),
            weighted_roc_auc=_opt_float(overall_raw.get("weighted_roc_auc")),
            macro_average_precision=_opt_float(overall_raw.get("macro_average_precision")),
            macro_f1=float(overall_raw["macro_f1"]),
            micro_f1=float(overall_raw["micro_f1"]),
            weighted_f1=float(overall_raw["weighted_f1"]),
            macro_precision=float(overall_raw["macro_precision"]),
            micro_precision=float(overall_raw["micro_precision"]),
            macro_sensitivity=float(overall_raw["macro_sensitivity"]),
            micro_sensitivity=float(overall_raw["micro_sensitivity"]),
            macro_specificity=float(overall_raw["macro_specificity"]),
            label_wise_binary_accuracy=float(overall_raw["label_wise_binary_accuracy"]),
            hamming_loss_known=float(overall_raw["hamming_loss_known"]),
            exact_match_ratio_known_labels=float(overall_raw["exact_match_ratio_known_labels"]),
        ),
        per_class=per_class,
    )


def _load_swin_training_history(csv_path: Path) -> list[TrainingEpochMetric]:
    if not csv_path.is_file():
        raise ResearchArtifactsUnavailableError(
            f"Required Swin training history CSV is missing: {csv_path.name}."
        )
    rows: list[TrainingEpochMetric] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                TrainingEpochMetric(
                    epoch=int(row["epoch"]),
                    train_loss=float(row["train_loss"]),
                    dev_loss=float(row["dev_loss"]),
                    dev_macro_auroc=_opt_float(row.get("dev_macro_auroc")),
                    dev_macro_f1=_opt_float(row.get("dev_macro_f1")),
                    lr=float(row["lr"]),
                    train_known_labels=int(row["train_known_labels"]),
                    dev_known_labels=int(row["dev_known_labels"]),
                    epoch_duration_s=float(row["epoch_duration_s"]),
                    peak_cuda_memory_mb=_opt_float(row.get("peak_cuda_memory_mb")),
                )
            )
    return rows


def _load_class_imbalance(csv_path: Path) -> list[ClassImbalanceRow]:
    if not csv_path.is_file():
        raise ResearchArtifactsUnavailableError(
            f"Required dataset imbalance CSV is missing: {csv_path.name}."
        )
    rows: list[ClassImbalanceRow] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            rows.append(
                ClassImbalanceRow(
                    split=str(row["split"]),
                    disease_label=str(row["disease_label"]),
                    positive=int(row["positive"]),
                    negative=int(row["negative"]),
                    uncertain=int(row["uncertain"]),
                    known_total=int(row["known_total"]),
                    total=int(row["total"]),
                    positive_prevalence_over_known=float(row["positive_prevalence_over_known"]),
                    neg_to_pos_ratio=_opt_float(row.get("neg_to_pos_ratio")),
                )
            )
    return rows


def _load_bootstrap(summary_path: Path, per_disease_path: Path) -> PairedBootstrapSummary:
    summary_raw = _load_json(summary_path)
    if not per_disease_path.is_file():
        raise ResearchArtifactsUnavailableError(
            f"Required paired bootstrap CSV is missing: {per_disease_path.name}."
        )
    agg_rows = [
        BootstrapAggregateRow(
            metric=str(item["metric"]),
            densenet_observed=float(item["DenseNet_observed"]),
            swin_observed=float(item["Swin_observed"]),
            observed_delta=float(item["observed_delta_DenseNet_minus_Swin"]),
            delta_bootstrap_mean=float(item["delta_bootstrap_mean"]),
            delta_ci_95_lower=float(item["delta_CI_95_lower"]),
            delta_ci_95_upper=float(item["delta_CI_95_upper"]),
            valid_replicates=int(item["valid_replicates"]),
        )
        for item in summary_raw["aggregate_results"]
    ]
    per_disease_rows: list[BootstrapPerDiseaseRow] = []
    with per_disease_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            per_disease_rows.append(
                BootstrapPerDiseaseRow(
                    disease_label=str(row["disease"]),
                    metric=str(row["metric"]),
                    densenet_observed=_opt_float(row.get("DenseNet_observed")),
                    swin_observed=_opt_float(row.get("Swin_observed")),
                    observed_delta=_opt_float(row.get("observed_delta")),
                    delta_ci_95_lower=_opt_float(row.get("delta_CI_95_lower")),
                    delta_ci_95_upper=_opt_float(row.get("delta_CI_95_upper")),
                    valid_replicates=int(row["valid_replicates"]),
                )
            )

    return PairedBootstrapSummary(
        bootstrap_replicates=int(summary_raw["bootstrap_replicates"]),
        seed=int(summary_raw["seed"]),
        resampling_unit=str(summary_raw["resampling_unit"]),
        unique_patients=int(summary_raw["unique_patients"]),
        images=int(summary_raw["images"]),
        aggregate_results=agg_rows,
        per_disease_results=per_disease_rows,
    )


def get_research_summary(
    *,
    project_root: Path = PROJECT_ROOT,
    api_prefix: str = "/api/v1",
) -> ResearchSummaryResponse:
    """Assemble verified DenseNet-121 & Swin-T research metrics strictly from saved files."""
    dataset_raw = _load_json(project_root / "artifacts" / "reports" / "dataset_statistics.json")
    imbalance_rows = _load_class_imbalance(
        project_root / "artifacts" / "reports" / "class_imbalance_analysis.csv"
    )

    dense_eval = _load_json(
        project_root / "reports" / "research" / "densenet121_overall_metrics.json"
    )
    dense_legacy = _load_json(project_root / "reports" / "densenet121_overall_metrics.json")
    swin_eval = _load_json(project_root / "reports" / "research" / "swin_t_overall_metrics.json")
    swin_history = _load_swin_training_history(
        project_root / "reports" / "research" / "swin_t_training_history.csv"
    )

    dense_history = [
        TrainingEpochMetric(
            epoch=int(item["epoch"]),
            train_loss=float(item["train_loss"]),
            dev_loss=float(item["dev_loss"]),
            dev_macro_auroc=_opt_float(item.get("dev_macro_auroc")),
            dev_macro_f1=_opt_float(item.get("dev_macro_f1")),
            lr=float(item["lr"]),
            train_known_labels=int(item["train_known_labels"]),
            dev_known_labels=int(item["dev_known_labels"]),
            epoch_duration_s=float(item["epoch_duration_s"]),
            peak_cuda_memory_mb=_opt_float(item.get("peak_cuda_memory_mb")),
        )
        for item in dense_legacy.get("training_history", [])
    ]

    dense_rel = "backend/ml/checkpoints/densenet121_full_unweighted.pt"
    swin_rel = "backend/ml/checkpoints/swin_t_full_unweighted.pt"
    dense_sha = str(dense_eval["checkpoint_sha256"]).upper()
    swin_sha = str(swin_eval["checkpoint_sha256"]).upper()

    try:
        dense_summary = EvaluatedModelSummary(
            architecture="densenet121",
            display_name="DenseNet-121",
            model_version=str(dense_eval["model_version"]),
            checkpoint_relative_path=dense_rel,
            checkpoint_sha256=dense_sha,
            provenance_verified=_verify_checkpoint_provenance(project_root, dense_rel, dense_sha),
            training_dataset=str(dense_eval["training_dataset"]),
            uncertainty_policy=str(dense_eval["uncertainty_policy"]),
            pos_weight_mode=str(dense_eval["pos_weight_mode"]),
            best_epoch=int(dense_eval["best_epoch"]),
            best_dev_loss=float(dense_eval["best_dev_loss"]),
            training_duration_s=float(dense_eval["training_duration_s"]),
            total_parameters=int(dense_eval["total_parameters"]),
            trainable_parameters=int(dense_eval["trainable_parameters"]),
            precision=str(dense_eval["precision"]),
            device=str(dense_eval["device"]),
            training_config_summary=(
                "ImageNet pretrained DenseNet-121; AdamW lr=1e-4, weight_decay=1e-4, "
                "batch_size=16, ReduceLROnPlateau(patience=2), U-Ignore unweighted masked BCE, "
                "selected at best epoch 4 on Colab T4."
            ),
            training_history=dense_history,
            dev_evaluation=_parse_split_eval("dev", dense_eval["splits"]["dev"]),
            official_valid_evaluation=_parse_split_eval(
                "official_valid", dense_eval["splits"]["official_valid"]
            ),
        )

        swin_summary = EvaluatedModelSummary(
            architecture="swin_t",
            display_name="Swin-Tiny",
            model_version=str(swin_eval["model_version"]),
            checkpoint_relative_path=swin_rel,
            checkpoint_sha256=swin_sha,
            provenance_verified=_verify_checkpoint_provenance(project_root, swin_rel, swin_sha),
            training_dataset=str(swin_eval["training_dataset"]),
            uncertainty_policy=str(swin_eval["uncertainty_policy"]),
            pos_weight_mode=str(swin_eval["pos_weight_mode"]),
            best_epoch=int(swin_eval["best_epoch"]),
            best_dev_loss=float(swin_eval["best_dev_loss"]),
            training_duration_s=float(swin_eval["training_duration_s"]),
            total_parameters=int(swin_eval["total_parameters"]),
            trainable_parameters=int(swin_eval["trainable_parameters"]),
            precision=str(swin_eval["precision"]),
            device=str(swin_eval["device"]),
            training_config_summary=(
                "ImageNet pretrained Swin-T; AdamW lr=5e-5, weight_decay=1e-4, batch_size=16, "
                "grad_clip=1.0, ReduceLROnPlateau(patience=2), U-Ignore unweighted masked BCE, "
                "selected at best epoch 8 on Kaggle T4."
            ),
            training_history=swin_history,
            dev_evaluation=_parse_split_eval("dev", swin_eval["splits"]["dev"]),
            official_valid_evaluation=_parse_split_eval(
                "official_valid", swin_eval["splits"]["official_valid"]
            ),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ResearchArtifactsUnavailableError(
            "Verified model evaluation JSON structure is incomplete or malformed."
        ) from exc

    bootstrap = _load_bootstrap(
        project_root / "reports" / "research" / "paired_bootstrap_summary.json",
        project_root / "reports" / "research" / "paired_bootstrap_per_disease.csv",
    )

    plots: list[ResearchPlotItem] = []
    plots_root = (project_root / "plots").resolve()
    for key, meta in ALLOWLISTED_RESEARCH_PLOTS.items():
        plot_path = (project_root / meta["rel_path"]).resolve()
        available = plot_path.is_file() and plot_path.is_relative_to(plots_root)
        plots.append(
            ResearchPlotItem(
                key=key,
                title=meta["title"],
                description=meta["description"],
                model_scope=meta["model_scope"],
                available=available,
                image_url=f"{api_prefix}/models/research-plots/{key}",
            )
        )

    counts = dataset_raw["counts"]
    return ResearchSummaryResponse(
        dataset_name="CheXpert-v1.0-small",
        labels=list(CHEXPERT_LABELS),
        dataset_counts=DatasetSplitCounts(
            total_train_csv_records=int(counts["total_train_csv_records"]),
            total_valid_csv_records=int(counts["total_valid_csv_records"]),
            total_records=int(counts["total_records"]),
            frontal_records=int(counts["frontal_records"]),
            lateral_records=int(counts["lateral_records"]),
            train_frontal_records=int(counts["train_frontal_records"]),
            train_lateral_records=int(counts["train_lateral_records"]),
            valid_frontal_records=int(counts["valid_frontal_records"]),
            valid_lateral_records=int(counts["valid_lateral_records"]),
            training_records=int(counts["training_records"]),
            development_records=int(counts["development_records"]),
            official_validation_records=int(counts["official_validation_records"]),
            unique_patients_train_split=int(counts["unique_patients_train_split"]),
            unique_patients_dev_split=int(counts["unique_patients_dev_split"]),
            unique_patients_official_valid=int(counts["unique_patients_official_valid"]),
            unique_patients_total=int(counts["unique_patients_total"]),
            patient_overlap_train_dev=int(counts["patient_overlap_train_dev"]),
        ),
        class_imbalance=imbalance_rows,
        models=[dense_summary, swin_summary],
        bootstrap=bootstrap,
        plots=plots,
        comparison_disclosures=[
            "Non-controlled empirical comparison: DenseNet-121 and Swin-Tiny differed in initialization, learning rate (1e-4 vs 5e-5), training schedule, GPU environment, and best selected epoch (epoch 4 vs epoch 8).",
            "Observed metric differences reflect the combined effect of architecture and training configuration, not architecture-only superiority.",
            "Classification thresholds were tuned strictly on the 38,132-image development split; official validation (202 images) remained completely held out.",
            "Both checkpoints were benchmarked deterministically in CPU FP32 via scripts/evaluate_checkpoint.py.",
        ],
        limitations=[
            "The official CheXpert validation cohort is small (202 frontal images from 200 unique patients) and exhibits substantial prevalence shift vs training data (e.g., Enlarged Cardiomediastinum: 51.98% official valid vs 5.07% train).",
            "Fracture has 0 positive cases in the official validation split (AUROC is undefined/N/A). Lung Lesion and Pleural Other have only 1 positive case each, yielding wide or unstable confidence intervals.",
            "Paired patient-level bootstrap intervals (5,000 replicates) quantify sampling uncertainty within these 200 patients, not external multi-center generalization.",
            "Neither checkpoint is clinically validated or cleared for autonomous diagnosis; predictions remain research decision-support signals requiring qualified clinician review.",
        ],
        manuscript=ManuscriptInfo(
            title="Comparative Deep Learning Evaluation for Multi-Label Chest X-ray Decision Support (IEEE Draft)",
            status="In preparation — not yet finalized or published",
            available=False,
            url=None,
            notes="A verified manuscript URL or PDF path will be linked once finalized and approved.",
        ),
        clinical_disclaimer=AI_CLINICAL_DISCLAIMER,
    )


def get_allowlisted_research_plot_bytes(
    plot_key: str,
    *,
    project_root: Path = PROJECT_ROOT,
) -> tuple[bytes, str]:
    """Read an allowlisted research plot PNG safely; never accepts arbitrary filesystem paths."""
    meta = ALLOWLISTED_RESEARCH_PLOTS.get(plot_key)
    if meta is None:
        raise NotFoundError("Requested research plot identifier is not in the allowlist.")

    plots_root = (project_root / "plots").resolve()
    resolved_path = (project_root / meta["rel_path"]).resolve()
    if not resolved_path.is_relative_to(plots_root) or not resolved_path.is_file():
        raise NotFoundError("Verified research plot file is currently unavailable.")

    return resolved_path.read_bytes(), "image/png"
