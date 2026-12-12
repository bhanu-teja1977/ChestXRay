import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { apiClient, ApiError } from './api/client'
import { AuthProvider } from './context/AuthContext'
import { DashboardPage } from './pages/DashboardPage'
import { LoginPage } from './pages/LoginPage'
import { PatientHistoryPage } from './pages/PatientHistoryPage'
import { PatientRegisterPage } from './pages/PatientRegisterPage'
import { PatientsListPage } from './pages/PatientsListPage'
import { PredictionResultsPage } from './pages/PredictionResultsPage'
import { ReportReviewPage } from './pages/ReportReviewPage'
import { XrayUploadPage } from './pages/XrayUploadPage'
import { ProtectedRoute } from './components/ProtectedRoute'
import type {
  DashboardSummary,
  ExplanationArtifact,
  Patient,
  PatientHistory,
  Prediction,
  Report,
  User,
  XrayImage,
} from './types/api'

const mockUser: User = {
  id: 'u-1',
  email: 'clinician@cxr.local',
  full_name: 'Dr. Maya Lin',
  role: 'HEALTHCARE_PROFESSIONAL',
  department: 'Radiology',
  license_number: 'LIC-101',
  is_active: true,
  created_at: '2026-12-09T00:00:00Z',
  last_login_at: null,
}

const mockPatient: Patient = {
  id: 'p-1',
  mrn: 'SYN-FE-001',
  full_name: 'Synthetic Test Patient',
  date_of_birth: '1985-04-12',
  sex: 'F',
  contact_phone: null,
  contact_email: null,
  clinical_notes: 'Synthetic test case',
  created_by_id: 'u-1',
  created_at: '2026-12-09T00:00:00Z',
  updated_at: '2026-12-09T00:00:00Z',
}

const mockXray: XrayImage = {
  id: 'x-1',
  patient_id: 'p-1',
  uploaded_by_id: 'u-1',
  original_filename: 'phantom.png',
  content_type: 'image/png',
  file_format: 'PNG',
  file_size_bytes: 2048,
  sha256_checksum: 'abcdef1234567890',
  width: 256,
  height: 256,
  color_mode: 'L',
  modality: 'DX',
  view_position: 'PA',
  clinical_indication: 'Screening',
  study_date: '2026-12-09',
  validation_status: 'VALID',
  image_url: '/api/v1/xrays/x-1/file',
  created_at: '2026-12-09T00:00:00Z',
}

const mockPrediction: Prediction = {
  id: 'pred-1',
  xray_image_id: 'x-1',
  patient_id: 'p-1',
  requested_by_id: 'u-1',
  status: 'COMPLETED',
  model_name: 'DenseNet-121 (Integration Test Double)',
  model_version: 'densenet121-test-double-v1',
  runtime_mode: 'integration_test',
  is_mock_or_test_mode: true,
  is_trained_model: false,
  inference_time_ms: 42.5,
  summary_text: 'Controlled test double prediction output.',
  error_message: null,
  disclaimer: 'INTEGRATION TEST MODE',
  results: [
    {
      id: 'res-1',
      disease_label: 'Cardiomegaly',
      probability: 0.72,
      threshold: 0.5,
      is_positive: true,
      rank: 1,
    },
    {
      id: 'res-2',
      disease_label: 'Effusion',
      probability: 0.24,
      threshold: 0.5,
      is_positive: false,
      rank: 2,
    },
  ],
  created_at: '2026-12-09T00:00:00Z',
  completed_at: '2026-12-09T00:00:01Z',
}

const mockArtifact: ExplanationArtifact = {
  id: 'art-1',
  prediction_id: 'pred-1',
  disease_label: 'Cardiomegaly',
  method: 'Grad-CAM',
  target_layer: 'features.norm5_post_relu',
  heatmap_width: 256,
  heatmap_height: 256,
  is_test_artifact: true,
  disclaimer: 'Grad-CAM is NOT precise anatomical lesion segmentation.',
  original_image_url: '/api/v1/xrays/x-1/file',
  heatmap_image_url: '/api/v1/explanations/artifacts/art-1/file?variant=heatmap',
  overlay_image_url: '/api/v1/explanations/artifacts/art-1/file?variant=overlay',
  created_at: '2026-12-09T00:00:02Z',
}

const mockReport: Report = {
  id: 'rep-1',
  prediction_id: 'pred-1',
  patient_id: 'p-1',
  xray_image_id: 'x-1',
  author_id: 'u-1',
  author_name: 'Dr. Maya Lin',
  title: 'AI-Assisted Report',
  model_name: 'DenseNet-121 (Integration Test Double)',
  model_version: 'densenet121-test-double-v1',
  is_ai_generated_draft: true,
  is_test_artifact: true,
  ai_draft_impression: 'AI-GENERATED DRAFT IMPRESSION',
  predicted_findings: [
    {
      disease_label: 'Cardiomegaly',
      probability: 0.72,
      threshold: 0.5,
      is_positive: true,
      rank: 1,
    },
  ],
  explainability_references: [],
  professional_observations: '',
  review_status: 'PENDING_REVIEW',
  disclaimer: 'AI-assisted draft only.',
  patient_reference: {
    id: 'p-1',
    mrn: 'SYN-FE-001',
    full_name: 'Synthetic Test Patient',
    date_of_birth: '1985-04-12',
    sex: 'F',
  },
  examination_details: {
    xray_image_id: 'x-1',
    original_filename: 'phantom.png',
    modality: 'DX',
    view_position: 'PA',
    study_date: '2026-12-09',
    clinical_indication: 'Screening',
    width: 256,
    height: 256,
    image_url: '/api/v1/xrays/x-1/file',
  },
  reviews: [],
  created_at: '2026-12-09T00:00:03Z',
  updated_at: '2026-12-09T00:00:03Z',
}

vi.mock('./components/AuthenticatedImage', () => ({
  AuthenticatedImage: ({ alt, testId }: { alt: string; testId?: string }) => (
    <img src="blob:mock" alt={alt} data-testid={testId} />
  ),
}))

describe('CXR Intelligence Frontend Components & Workflows', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    window.localStorage.clear()
  })

  it('validates login form and handles API authentication errors', async () => {
    const user = userEvent.setup()
    vi.spyOn(apiClient, 'login').mockRejectedValue(new ApiError('Invalid email or password.', 401))

    render(
      <MemoryRouter initialEntries={['/login']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<LoginPage />} />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    )

    await user.click(screen.getByTestId('login-submit'))
    expect(screen.getByTestId('login-error')).toHaveTextContent(/valid clinical email/i)

    await user.type(screen.getByTestId('login-email'), 'clinician@cxr.local')
    await user.type(screen.getByTestId('login-password'), 'WrongPassword1')
    await user.click(screen.getByTestId('login-submit'))

    expect(await screen.findByTestId('login-error')).toHaveTextContent('Invalid email or password.')
  })

  it('redirects unauthenticated access to protected routes', async () => {
    render(
      <MemoryRouter initialEntries={['/dashboard']}>
        <AuthProvider>
          <Routes>
            <Route path="/login" element={<div data-testid="login-marker">Login Screen</div>} />
            <Route
              path="/dashboard"
              element={
                <ProtectedRoute>
                  <div>Private Dashboard</div>
                </ProtectedRoute>
              }
            />
          </Routes>
        </AuthProvider>
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('login-marker')).toBeInTheDocument()
  })

  it('renders live dashboard statistics from backend API', async () => {
    const dash: DashboardSummary = {
      total_patients: 7,
      total_xray_images: 11,
      total_analyzed_images: 9,
      total_predictions: 9,
      pending_reports: 3,
      approved_reports: 5,
      rejected_reports: 1,
      primary_model_status: {
        model_name: 'DenseNet-121',
        architecture: 'densenet121',
        model_version: 'unavailable',
        runtime_mode: 'strict',
        inference_available: false,
        is_trained: false,
        is_mock_or_test_mode: false,
        pretrained_backbone_only: false,
        checkpoint_exists: false,
        training_dataset: null,
        status_code: 'UNAVAILABLE_NO_TRAINED_CHECKPOINT',
        message: 'Checkpoint unavailable.',
        instructions: 'Provide checkpoint.',
        labels: [],
        thresholds: {},
      },
      comparison_model_status: {
        model_name: 'Swin Transformer (swin_t)',
        architecture: 'swin_t',
        model_version: 'unavailable',
        runtime_mode: 'strict',
        inference_available: false,
        is_trained: false,
        is_mock_or_test_mode: false,
        pretrained_backbone_only: false,
        checkpoint_exists: false,
        training_dataset: null,
        status_code: 'UNAVAILABLE_NO_TRAINED_CHECKPOINT',
        message: 'Not trained.',
        instructions: 'Train Swin-T.',
        labels: [],
        thresholds: {},
      },
      recent_predictions: [],
      recent_activity: [],
    }
    vi.spyOn(apiClient, 'getDashboardSummary').mockResolvedValue(dash)

    render(
      <MemoryRouter>
        <DashboardPage />
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('stat-total-patients')).toHaveTextContent('7')
    expect(screen.getByTestId('stat-analyzed-images')).toHaveTextContent('9')
    expect(screen.getByTestId('stat-pending-reports')).toHaveTextContent('3')
    expect(screen.getByTestId('primary-model-card')).toHaveTextContent('Inference Unavailable')
  })

  it('supports patient creation and patient search', async () => {
    const user = userEvent.setup()
    const createSpy = vi.spyOn(apiClient, 'createPatient').mockResolvedValue(mockPatient)
    const listSpy = vi.spyOn(apiClient, 'listPatients').mockResolvedValue({
      items: [mockPatient],
      total: 1,
      page: 1,
      page_size: 15,
      total_pages: 1,
    })

    render(
      <MemoryRouter initialEntries={['/patients/new']}>
        <Routes>
          <Route path="/patients/new" element={<PatientRegisterPage />} />
          <Route path="/patients/:id" element={<div data-testid="patient-created-view">Created</div>} />
        </Routes>
      </MemoryRouter>,
    )

    await user.type(screen.getByTestId('patient-mrn'), 'SYN-FE-001')
    await user.type(screen.getByTestId('patient-full-name'), 'Synthetic Test Patient')
    await user.type(screen.getByTestId('patient-dob'), '1985-04-12')
    await user.click(screen.getByTestId('patient-register-submit'))

    await waitFor(() => expect(createSpy).toHaveBeenCalledTimes(1))
    expect(await screen.findByTestId('patient-created-view')).toBeInTheDocument()

    render(
      <MemoryRouter>
        <PatientsListPage />
      </MemoryRouter>,
    )
    expect(await screen.findByTestId('patient-row-SYN-FE-001')).toBeInTheDocument()
    await user.type(screen.getByTestId('patient-search-input'), 'SYN-FE-001')
    await user.click(screen.getByTestId('patient-search-submit'))
    await waitFor(() => expect(listSpy).toHaveBeenCalledWith('SYN-FE-001', 1, 15))
  })

  it('validates upload form file extensions and displays upload error on invalid file', async () => {
    const user = userEvent.setup({ applyAccept: false })
    vi.spyOn(apiClient, 'listPatients').mockResolvedValue({
      items: [mockPatient],
      total: 1,
      page: 1,
      page_size: 100,
      total_pages: 1,
    })
    vi.spyOn(apiClient, 'getModelsStatus').mockResolvedValue({
      primary_model: {
        model_name: 'DenseNet-121',
        architecture: 'densenet121',
        model_version: 'densenet121-test-double-v1',
        runtime_mode: 'integration_test',
        inference_available: true,
        is_trained: false,
        is_mock_or_test_mode: true,
        pretrained_backbone_only: false,
        checkpoint_exists: false,
        training_dataset: null,
        status_code: 'INTEGRATION_TEST_DOUBLE_ACTIVE',
        message: 'Integration test mode',
        instructions: '',
        labels: [],
        thresholds: {},
      },
      comparison_model: {
        model_name: 'Swin Transformer',
        architecture: 'swin_t',
        model_version: 'unavailable',
        runtime_mode: 'integration_test',
        inference_available: false,
        is_trained: false,
        is_mock_or_test_mode: false,
        pretrained_backbone_only: false,
        checkpoint_exists: false,
        training_dataset: null,
        status_code: 'UNAVAILABLE_NO_TRAINED_CHECKPOINT',
        message: 'Not trained',
        instructions: '',
        labels: [],
        thresholds: {},
      },
    })

    render(
      <MemoryRouter>
        <XrayUploadPage />
      </MemoryRouter>,
    )

    await screen.findByText(/Synthetic Test Patient/i)
    const badFile = new File(['bad'], 'notes.txt', { type: 'text/plain' })
    const input = screen.getByTestId('xray-file-input') as HTMLInputElement
    await user.upload(input, badFile)
    expect(await screen.findByTestId('upload-error')).toHaveTextContent(/Invalid file extension/i)
  })

  it('displays prediction probabilities and generates Grad-CAM visualization', async () => {
    const user = userEvent.setup()
    vi.spyOn(apiClient, 'getPrediction').mockResolvedValue(mockPrediction)
    vi.spyOn(apiClient, 'getXray').mockResolvedValue(mockXray)
    vi.spyOn(apiClient, 'listExplanations').mockResolvedValue([])
    const explSpy = vi.spyOn(apiClient, 'createExplanation').mockResolvedValue(mockArtifact)

    render(
      <MemoryRouter initialEntries={['/predictions/pred-1']}>
        <Routes>
          <Route path="/predictions/:id" element={<PredictionResultsPage />} />
        </Routes>
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('disease-row-Cardiomegaly')).toHaveTextContent('72.0%')
    expect(screen.getByTestId('test-mode-warning-banner')).toBeInTheDocument()

    await user.click(screen.getByTestId('generate-gradcam-button'))
    await waitFor(() => expect(explSpy).toHaveBeenCalledWith('pred-1', 'Cardiomegaly'))

    expect(await screen.findByTestId('gradcam-original-image')).toBeInTheDocument()
    expect(screen.getByTestId('gradcam-heatmap-image')).toBeInTheDocument()
    expect(screen.getByTestId('gradcam-overlay-image')).toBeInTheDocument()
    expect(screen.getByTestId('gradcam-selected-class')).toHaveTextContent('Cardiomegaly')
  })

  it('supports editing observations and approving report in Review workflow', async () => {
    const user = userEvent.setup()
    const savedReport = { ...mockReport, professional_observations: 'Reviewed cardiothoracic ratio.' }
    const approvedReport: Report = {
      ...savedReport,
      review_status: 'APPROVED',
      is_ai_generated_draft: false,
      reviews: [
        {
          id: 'rev-1',
          report_id: 'rep-1',
          reviewer_id: mockUser.id,
          reviewer_name: mockUser.full_name,
          reviewer_email: mockUser.email,
          decision: 'APPROVED',
          comments: 'Clinically verified.',
          reviewed_at: '2026-12-09T00:05:00Z',
        },
      ],
    }

    vi.spyOn(apiClient, 'getReport').mockResolvedValue(mockReport)
    const updateSpy = vi.spyOn(apiClient, 'updateReport').mockResolvedValue(savedReport)
    const reviewSpy = vi.spyOn(apiClient, 'reviewReport').mockResolvedValue(approvedReport)

    render(
      <MemoryRouter initialEntries={['/reports/rep-1']}>
        <Routes>
          <Route path="/reports/:id" element={<ReportReviewPage />} />
        </Routes>
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('ai-draft-badge')).toBeInTheDocument()
    await user.type(
      screen.getByTestId('professional-observations-input'),
      'Reviewed cardiothoracic ratio.',
    )
    await user.click(screen.getByTestId('save-report-button'))
    await waitFor(() => expect(updateSpy).toHaveBeenCalled())

    await user.type(screen.getByTestId('review-comments-input'), 'Clinically verified.')
    await user.click(screen.getByTestId('approve-report-button'))
    await waitFor(() =>
      expect(reviewSpy).toHaveBeenCalledWith('rep-1', {
        decision: 'APPROVED',
        comments: 'Clinically verified.',
      }),
    )

    expect(await screen.findByTestId('review-history-list')).toHaveTextContent('Dr. Maya Lin')
  })

  it('renders patient history records bound to the selected patient', async () => {
    const history: PatientHistory = {
      patient: mockPatient,
      total_xrays: 1,
      total_predictions: 1,
      total_reports: 1,
      entries: [
        {
          xray_image: mockXray,
          predictions: [mockPrediction],
          explanations: [mockArtifact],
          reports: [mockReport],
        },
      ],
    }
    vi.spyOn(apiClient, 'getPatientHistory').mockResolvedValue(history)

    render(
      <MemoryRouter initialEntries={['/patients/p-1/history']}>
        <Routes>
          <Route path="/patients/:id/history" element={<PatientHistoryPage />} />
        </Routes>
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('patient-history-list')).toHaveTextContent('phantom.png')
    expect(screen.getByTestId('patient-history-list')).toHaveTextContent('Cardiomegaly')
    expect(screen.getByTestId('patient-history-list')).toHaveTextContent('PENDING_REVIEW')
  })
})
