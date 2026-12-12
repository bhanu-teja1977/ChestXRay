export type UserRole = 'ADMIN' | 'HEALTHCARE_PROFESSIONAL'
export type PatientSex = 'M' | 'F' | 'O' | 'U'
export type PredictionStatus = 'PENDING' | 'PROCESSING' | 'COMPLETED' | 'FAILED' | 'UNAVAILABLE'
export type ReviewStatus = 'DRAFT' | 'PENDING_REVIEW' | 'APPROVED' | 'REJECTED'
export type ReviewDecision = 'APPROVED' | 'REJECTED'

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
  pending_reports: number
  approved_reports: number
  rejected_reports: number
  primary_model_status: ModelStatus
  comparison_model_status: ModelStatus
  recent_predictions: RecentPredictionSummary[]
  recent_activity: ActivityLogItem[]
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
