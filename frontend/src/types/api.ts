export type UserRole = 'ADMIN' | 'HEALTHCARE_PROFESSIONAL'
export type PatientSex = 'M' | 'F' | 'O' | 'U'
export type PredictionStatus = 'PENDING' | 'PROCESSING' | 'COMPLETED' | 'FAILED' | 'UNAVAILABLE'
export type ReviewStatus = 'DRAFT' | 'PENDING_REVIEW' | 'APPROVED' | 'REJECTED'
export type ReviewDecision = 'APPROVED' | 'REJECTED'
export type ModelArchitecture = 'densenet121' | 'swin_t'
export type AnalysisExecutionMode = ModelArchitecture | 'compare'

export interface User {
  id: string
  email: string
  full_name: string
  role: UserRole
  department: string | null
  license_number: string | null
  is_active: boolean
  created_at: string
  last_login_at: string | null
}

export interface TokenResponse {
  access_token: string
  refresh_token: string
  token_type: string
  expires_in_seconds: number
  user: User
}

export interface Patient {
  id: string
  mrn: string
  full_name: string
  date_of_birth: string
  sex: PatientSex
  contact_phone: string | null
  contact_email: string | null
  clinical_notes: string | null
  created_by_id: string
  created_at: string
  updated_at: string
}

export interface PaginatedResponse<T> {
  items: T[]
  total: number
  page: number
  page_size: number
  total_pages: number
}

export interface XrayImage {
  id: string
  patient_id: string
  uploaded_by_id: string
  original_filename: string
  content_type: string
  file_format: string
  file_size_bytes: number
  sha256_checksum: string
  width: number
  height: number
  color_mode: string
  modality: string
  view_position: string | null
  clinical_indication: string | null
  study_date: string | null
  validation_status: string
  image_url: string
  created_at: string
}

export interface PredictionResultItem {
  id: string
  disease_label: string
  probability: number
  threshold: number
  is_positive: boolean
  rank: number
}

export interface Prediction {
  id: string
  xray_image_id: string
  patient_id: string
  requested_by_id: string
  status: PredictionStatus
  model_name: string
  model_version: string
  runtime_mode: string
  is_mock_or_test_mode: boolean
  is_trained_model: boolean
  inference_time_ms: number | null
  summary_text: string | null
  error_message: string | null
  disclaimer: string
  results: PredictionResultItem[]
  created_at: string
  completed_at: string | null
}

export interface PredictionStatusPayload {
  id: string
  status: PredictionStatus
  model_name: string
  model_version: string
  runtime_mode: string
  is_mock_or_test_mode: boolean
  is_trained_model: boolean
  inference_time_ms: number | null
  error_message: string | null
  created_at: string
  completed_at: string | null
}

export interface ExplanationArtifact {
  id: string
  prediction_id: string
  disease_label: string
  method: string
  target_layer: string
  heatmap_width: number
  heatmap_height: number
  is_test_artifact: boolean
  disclaimer: string
  original_image_url: string
  heatmap_image_url: string
  overlay_image_url: string
  created_at: string
}

export interface ReviewItem {
  id: string
  report_id: string
  reviewer_id: string
  reviewer_name: string
  reviewer_email: string
  decision: ReviewDecision
  comments: string | null
  reviewed_at: string
}

export interface Report {
  id: string
  prediction_id: string
  patient_id: string
  xray_image_id: string
  author_id: string
  author_name: string
  title: string
  model_name: string
  model_version: string
  is_ai_generated_draft: boolean
  is_test_artifact: boolean
  ai_draft_impression: string
  predicted_findings: Array<{
    disease_label: string
    probability: number
    threshold: number
    is_positive: boolean
    rank: number
  }>
  explainability_references: Array<{
    artifact_id: string
    disease_label: string
    method: string
    target_layer: string
    is_test_artifact: boolean
    heatmap_image_url: string
    overlay_image_url: string
  }>
  professional_observations: string
  review_status: ReviewStatus
  disclaimer: string
  patient_reference: {
    id: string
    mrn: string
    full_name: string
    date_of_birth: string
    sex: string
  }
  examination_details: {
    xray_image_id: string
    original_filename: string
    modality: string
    view_position: string | null
    study_date: string | null
    clinical_indication: string | null
    width: number
    height: number
    image_url: string
  }
  reviews: ReviewItem[]
  created_at: string
  updated_at: string
}

export interface ModelStatus {
  model_name: string
  architecture: string
  model_version: string
  runtime_mode: string
  inference_available: boolean
  is_trained: boolean
  is_mock_or_test_mode: boolean
  pretrained_backbone_only: boolean
  checkpoint_exists: boolean
  training_dataset: string | null
  status_code: string
  message: string
  instructions: string
  labels: string[]
  thresholds: Record<string, number>
  parameter_count?: number | null
  best_epoch?: number | null
  best_dev_loss?: number | null
  validation_metrics?: Record<string, number> | null
}

export interface ModelComparisonEntry {
  architecture: ModelArchitecture
  available: boolean
  status_code: string
  message: string
  prediction: Prediction | null
}

export interface PredictionCompareResponse {
  xray_image_id: string
  patient_id: string
  densenet121: ModelComparisonEntry
  swin_t: ModelComparisonEntry
  top_agreement: boolean | null
  positive_label_overlap: string[]
  disclaimer: string
}

export interface DiseaseDistributionItem {
  disease_label: string
  total_evaluated: number
  positive_count: number
  negative_count: number
  positive_rate: number
  mean_confidence: number
}

export interface ModelUsageItem {
  architecture: string
  model_name: string
  prediction_count: number
  trained_prediction_count: number
  mean_inference_time_ms: number | null
}

export interface RecentPredictionSummary {
  prediction_id: string
  patient_id: string
  patient_name: string
  patient_mrn: string
  xray_image_id: string
  status: PredictionStatus
  model_name: string
  model_version: string
  is_mock_or_test_mode: boolean
  top_disease: string | null
  top_probability: number | null
  positive_labels: string[]
  report_id: string | null
  report_review_status: ReviewStatus | null
  created_at: string
}

export interface ActivityLogItem {
  id: string
  action: string
  resource_type: string
  resource_id: string | null
  actor_name: string | null
  actor_email: string | null
  details: Record<string, unknown>
  created_at: string
}

export interface DashboardSummary {
  total_patients: number
  total_xray_images: number
  total_analyzed_images: number
  total_predictions: number
  completed_predictions?: number
  pending_reports: number
  approved_reports: number
  rejected_reports: number
  primary_model_status: ModelStatus
  comparison_model_status: ModelStatus
  recent_predictions: RecentPredictionSummary[]
  recent_activity: ActivityLogItem[]
  disease_distribution?: DiseaseDistributionItem[]
  model_usage?: ModelUsageItem[]
}

export interface DatasetSplitCounts {
  total_train_csv_records: number
  total_valid_csv_records: number
  total_records: number
  frontal_records: number
  lateral_records: number
  train_frontal_records: number
  train_lateral_records: number
  valid_frontal_records: number
  valid_lateral_records: number
  training_records: number
  development_records: number
  official_validation_records: number
  unique_patients_train_split: number
  unique_patients_dev_split: number
  unique_patients_official_valid: number
  unique_patients_total: number
  patient_overlap_train_dev: number
}

export interface ClassImbalanceRow {
  split: string
  disease_label: string
  positive: number
  negative: number
  uncertain: number
  known_total: number
  total: number
  positive_prevalence_over_known: number
  neg_to_pos_ratio: number | null
}

export interface TrainingEpochMetric {
  epoch: number
  train_loss: number
  dev_loss: number
  dev_macro_auroc: number | null
  dev_macro_f1: number | null
  lr: number
  train_known_labels: number
  dev_known_labels: number
  epoch_duration_s: number
  peak_cuda_memory_mb: number | null
}

export interface OverallEvalMetrics {
  macro_roc_auc: number | null
  micro_roc_auc: number | null
  weighted_roc_auc: number | null
  macro_average_precision: number | null
  macro_f1: number
  micro_f1: number
  weighted_f1: number
  macro_precision: number
  micro_precision: number
  macro_sensitivity: number
  micro_sensitivity: number
  macro_specificity: number
  label_wise_binary_accuracy: number
  hamming_loss_known: number
  exact_match_ratio_known_labels: number
}

export interface PerClassEvalMetric {
  disease_label: string
  threshold: number
  auroc: number | null
  average_precision: number | null
  precision: number
  recall_sensitivity: number
  specificity: number
  f1_score: number
  accuracy: number
  support_positive: number
  support_negative: number
  support_uncertain: number
  prevalence_known: number
  tp: number
  fp: number
  tn: number
  fn: number
}

export interface SplitEvaluationSummary {
  split_name: string
  num_samples: number
  total_known_labels: number
  total_uncertain_labels: number
  unavailable_roc_classes: string[]
  mean_latency_ms: number | null
  median_latency_ms: number | null
  p95_latency_ms: number | null
  single_sample_latency_ms: number | null
  overall: OverallEvalMetrics
  per_class: PerClassEvalMetric[]
}

export interface EvaluatedModelSummary {
  architecture: string
  display_name: string
  model_version: string
  checkpoint_relative_path: string
  checkpoint_sha256: string
  provenance_verified: boolean
  training_dataset: string
  uncertainty_policy: string
  pos_weight_mode: string
  best_epoch: number
  best_dev_loss: number
  training_duration_s: number
  total_parameters: number
  trainable_parameters: number
  precision: string
  device: string
  training_config_summary: string
  training_history: TrainingEpochMetric[]
  dev_evaluation: SplitEvaluationSummary
  official_valid_evaluation: SplitEvaluationSummary
}

export interface BootstrapAggregateRow {
  metric: string
  densenet_observed: number
  swin_observed: number
  observed_delta: number
  delta_bootstrap_mean: number
  delta_ci_95_lower: number
  delta_ci_95_upper: number
  valid_replicates: number
}

export interface BootstrapPerDiseaseRow {
  disease_label: string
  metric: string
  densenet_observed: number | null
  swin_observed: number | null
  observed_delta: number | null
  delta_ci_95_lower: number | null
  delta_ci_95_upper: number | null
  valid_replicates: number
}

export interface PairedBootstrapSummary {
  bootstrap_replicates: number
  seed: number
  resampling_unit: string
  unique_patients: number
  images: number
  aggregate_results: BootstrapAggregateRow[]
  per_disease_results: BootstrapPerDiseaseRow[]
}

export interface ResearchPlotItem {
  key: string
  title: string
  description: string
  model_scope: string
  available: boolean
  image_url: string
}

export interface ManuscriptInfo {
  title: string
  status: string
  available: boolean
  url: string | null
  notes: string
}

export interface ResearchSummary {
  dataset_name: string
  labels: string[]
  dataset_counts: DatasetSplitCounts
  class_imbalance: ClassImbalanceRow[]
  models: EvaluatedModelSummary[]
  bootstrap: PairedBootstrapSummary
  plots: ResearchPlotItem[]
  comparison_disclosures: string[]
  limitations: string[]
  manuscript: ManuscriptInfo
  clinical_disclaimer: string
}

export interface PatientHistoryEntry {
  xray_image: XrayImage
  predictions: Prediction[]
  explanations: ExplanationArtifact[]
  reports: Report[]
}

export interface PatientHistory {
  patient: Patient
  total_xrays: number
  total_predictions: number
  total_reports: number
  entries: PatientHistoryEntry[]
}
