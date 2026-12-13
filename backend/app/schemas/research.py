"""Typed schemas for verified CheXpert research artifacts, model comparisons, and bootstrap CIs."""

from __future__ import annotations

from pydantic import BaseModel


class DatasetSplitCounts(BaseModel):
    total_train_csv_records: int
    total_valid_csv_records: int
    total_records: int
    frontal_records: int
    lateral_records: int
    train_frontal_records: int
    train_lateral_records: int
    valid_frontal_records: int
    valid_lateral_records: int
    training_records: int
    development_records: int
    official_validation_records: int
    unique_patients_train_split: int
    unique_patients_dev_split: int
    unique_patients_official_valid: int
    unique_patients_total: int
    patient_overlap_train_dev: int


class ClassImbalanceRow(BaseModel):
    split: str
    disease_label: str
    positive: int
    negative: int
    uncertain: int
    known_total: int
    total: int
    positive_prevalence_over_known: float
    neg_to_pos_ratio: float | None = None


class TrainingEpochMetric(BaseModel):
    epoch: int
    train_loss: float
    dev_loss: float
    dev_macro_auroc: float | None = None
    dev_macro_f1: float | None = None
    lr: float
    train_known_labels: int
    dev_known_labels: int
    epoch_duration_s: float
    peak_cuda_memory_mb: float | None = None


class OverallEvalMetrics(BaseModel):
    macro_roc_auc: float | None = None
    micro_roc_auc: float | None = None
    weighted_roc_auc: float | None = None
    macro_average_precision: float | None = None
    macro_f1: float
    micro_f1: float
    weighted_f1: float
    macro_precision: float
    micro_precision: float
    macro_sensitivity: float
    micro_sensitivity: float
    macro_specificity: float
    label_wise_binary_accuracy: float
    hamming_loss_known: float
    exact_match_ratio_known_labels: float


class PerClassEvalMetric(BaseModel):
    disease_label: str
    threshold: float
    auroc: float | None = None
    average_precision: float | None = None
    precision: float
    recall_sensitivity: float
    specificity: float
    f1_score: float
    accuracy: float
    support_positive: int
    support_negative: int
    support_uncertain: int
    prevalence_known: float
    tp: int
    fp: int
    tn: int
    fn: int


class SplitEvaluationSummary(BaseModel):
    split_name: str
    num_samples: int
    total_known_labels: int
    total_uncertain_labels: int
    unavailable_roc_classes: list[str]
    mean_latency_ms: float | None = None
    median_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    single_sample_latency_ms: float | None = None
    overall: OverallEvalMetrics
    per_class: list[PerClassEvalMetric]


class EvaluatedModelSummary(BaseModel):
    architecture: str
    display_name: str
    model_version: str
    checkpoint_relative_path: str
    checkpoint_sha256: str
    provenance_verified: bool
    training_dataset: str
    uncertainty_policy: str
    pos_weight_mode: str
    best_epoch: int
    best_dev_loss: float
    training_duration_s: float
    total_parameters: int
    trainable_parameters: int
    precision: str
    device: str
    training_config_summary: str
    training_history: list[TrainingEpochMetric]
    dev_evaluation: SplitEvaluationSummary
    official_valid_evaluation: SplitEvaluationSummary


class BootstrapAggregateRow(BaseModel):
    metric: str
    densenet_observed: float
    swin_observed: float
    observed_delta: float
    delta_bootstrap_mean: float
    delta_ci_95_lower: float
    delta_ci_95_upper: float
    valid_replicates: int


class BootstrapPerDiseaseRow(BaseModel):
    disease_label: str
    metric: str
    densenet_observed: float | None = None
    swin_observed: float | None = None
    observed_delta: float | None = None
    delta_ci_95_lower: float | None = None
    delta_ci_95_upper: float | None = None
    valid_replicates: int


class PairedBootstrapSummary(BaseModel):
    bootstrap_replicates: int
    seed: int
    resampling_unit: str
    unique_patients: int
    images: int
    aggregate_results: list[BootstrapAggregateRow]
    per_disease_results: list[BootstrapPerDiseaseRow]


class ResearchPlotItem(BaseModel):
    key: str
    title: str
    description: str
    model_scope: str
    available: bool
    image_url: str


class ManuscriptInfo(BaseModel):
    title: str
    status: str
    available: bool
    url: str | None = None
    notes: str


class ResearchSummaryResponse(BaseModel):
    dataset_name: str
    labels: list[str]
    dataset_counts: DatasetSplitCounts
    class_imbalance: list[ClassImbalanceRow]
    models: list[EvaluatedModelSummary]
    bootstrap: PairedBootstrapSummary
    plots: list[ResearchPlotItem]
    comparison_disclosures: list[str]
    limitations: list[str]
    manuscript: ManuscriptInfo
    clinical_disclaimer: str
