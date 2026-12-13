import { MemoryRouter, Route, Routes } from 'react-router-dom'
import { render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { beforeEach, describe, expect, it, vi } from 'vitest'
import { apiClient } from './api/client'
import { ModelComparisonPage } from './pages/ModelComparisonPage'
import { ModelInfoPage } from './pages/ModelInfoPage'
import { ResearchStatisticsPage } from './pages/ResearchStatisticsPage'
import { XrayUploadPage } from './pages/XrayUploadPage'
import type {
  ModelStatus,
  Patient,
  Prediction,
  PredictionCompareResponse,
  ResearchSummary,
  XrayImage,
} from './types/api'

vi.mock('./components/AuthenticatedImage', () => ({
  AuthenticatedImage: ({ alt, testId }: { alt: string; testId?: string }) => (
    <img src="blob:mock" alt={alt} data-testid={testId} />
  ),
}))

const mockDenseStatus: ModelStatus = {
  model_name: 'DenseNet-121',
  architecture: 'densenet121',
  model_version: 'densenet121-cxr-v2.1.0-full-unweighted',
  runtime_mode: 'strict',
  inference_available: true,
  is_trained: true,
  is_mock_or_test_mode: false,
  pretrained_backbone_only: false,
  checkpoint_exists: true,
  training_dataset: 'CheXpert-v1.0-small',
  status_code: 'TRAINED_CHECKPOINT_READY',
  message: 'Trained DenseNet-121 ready.',
  instructions: '',
  labels: ['No Finding', 'Cardiomegaly', 'Pleural Effusion'],
  thresholds: { 'No Finding': 0.21, Cardiomegaly: 0.26, 'Pleural Effusion': 0.35 },
  parameter_count: 6968206,
  best_epoch: 4,
  best_dev_loss: 0.274511,
}

const mockSwinStatus: ModelStatus = {
  model_name: 'Swin Transformer (swin_t)',
  architecture: 'swin_t',
  model_version: 'swin_t-cxr-vswin-t-cxr-v1.0',
  runtime_mode: 'strict',
  inference_available: true,
  is_trained: true,
  is_mock_or_test_mode: false,
  pretrained_backbone_only: false,
  checkpoint_exists: true,
  training_dataset: 'CheXpert-v1.0-small',
  status_code: 'TRAINED_CHECKPOINT_READY',
  message: 'Trained Swin-Tiny ready.',
  instructions: '',
  labels: ['No Finding', 'Cardiomegaly', 'Pleural Effusion'],
  thresholds: { 'No Finding': 0.26, Cardiomegaly: 0.21, 'Pleural Effusion': 0.35 },
  parameter_count: 27530120,
  best_epoch: 8,
  best_dev_loss: 0.308257,
}

const mockResearchSummary: ResearchSummary = {
  dataset_name: 'CheXpert-v1.0-small',
  labels: ['No Finding', 'Cardiomegaly', 'Fracture'],
  dataset_counts: {
    total_train_csv_records: 223414,
    total_valid_csv_records: 234,
    total_records: 223648,
    frontal_records: 191229,
    lateral_records: 32419,
    train_frontal_records: 191027,
    train_lateral_records: 32387,
    valid_frontal_records: 202,
    valid_lateral_records: 32,
    training_records: 152895,
    development_records: 38132,
    official_validation_records: 202,
    unique_patients_train_split: 51627,
    unique_patients_dev_split: 12907,
    unique_patients_official_valid: 200,
    unique_patients_total: 64734,
    patient_overlap_train_dev: 0,
  },
  class_imbalance: [
    {
      split: 'train',
      disease_label: 'Cardiomegaly',
      positive: 18604,
      negative: 128940,
      uncertain: 5351,
      known_total: 147544,
      total: 152895,
      positive_prevalence_over_known: 0.126091,
      neg_to_pos_ratio: 6.9308,
    },
    {
      split: 'official_valid',
      disease_label: 'Cardiomegaly',
      positive: 66,
      negative: 136,
      uncertain: 0,
      known_total: 202,
      total: 202,
      positive_prevalence_over_known: 0.326733,
      neg_to_pos_ratio: 2.0606,
    },
  ],
  models: [
    {
      architecture: 'densenet121',
      display_name: 'DenseNet-121',
      model_version: 'densenet121-cxr-v2.1.0-full-unweighted',
      checkpoint_relative_path: 'backend/ml/checkpoints/densenet121_full_unweighted.pt',
      checkpoint_sha256: '49397D8EE2D6E61399F030E3865F4FF960D21EDC23099C183C5ABE30968007A8',
      provenance_verified: true,
      training_dataset: 'CheXpert-v1.0-small',
      uncertainty_policy: 'U-Ignore',
      pos_weight_mode: 'none',
      best_epoch: 4,
      best_dev_loss: 0.274511,
      training_duration_s: 7701.02,
      total_parameters: 6968206,
      trainable_parameters: 6968206,
      precision: 'fp32',
      device: 'cpu',
      training_config_summary: 'DenseNet-121 AdamW lr=1e-4, Epoch 4.',
      training_history: [
        {
          epoch: 1,
          train_loss: 0.2966,
          dev_loss: 0.2829,
          dev_macro_auroc: 0.7913,
          dev_macro_f1: 0.2937,
          lr: 0.0001,
          train_known_labels: 2044054,
          dev_known_labels: 510237,
          epoch_duration_s: 2033.6,
          peak_cuda_memory_mb: null,
        },
        {
          epoch: 4,
          train_loss: 0.2683,
          dev_loss: 0.2745,
          dev_macro_auroc: 0.8073,
          dev_macro_f1: 0.3501,
          lr: 0.0001,
          train_known_labels: 2044054,
          dev_known_labels: 510237,
          epoch_duration_s: 1850.0,
          peak_cuda_memory_mb: null,
        },
      ],
      dev_evaluation: {
        split_name: 'dev',
        num_samples: 38132,
        total_known_labels: 510237,
        total_uncertain_labels: 23611,
        unavailable_roc_classes: [],
        mean_latency_ms: 79.62,
        median_latency_ms: 79.31,
        p95_latency_ms: 83.01,
        single_sample_latency_ms: 94.04,
        overall: {
          macro_roc_auc: 0.8073,
          micro_roc_auc: 0.9075,
          weighted_roc_auc: 0.8257,
          macro_average_precision: 0.4258,
          macro_f1: 0.4511,
          micro_f1: 0.6491,
          weighted_f1: 0.6637,
          macro_precision: 0.4008,
          micro_precision: 0.5638,
          macro_sensitivity: 0.533,
          micro_sensitivity: 0.7648,
          macro_specificity: 0.841,
          label_wise_binary_accuracy: 0.8518,
          hamming_loss_known: 0.1482,
          exact_match_ratio_known_labels: 0.124,
        },
        per_class: [
          {
            disease_label: 'Cardiomegaly',
            threshold: 0.26,
            auroc: 0.82,
            average_precision: 0.4,
            precision: 0.41,
            recall_sensitivity: 0.5,
            specificity: 0.89,
            f1_score: 0.45,
            accuracy: 0.85,
            support_positive: 4781,
            support_negative: 31995,
            support_uncertain: 1356,
            prevalence_known: 0.13,
            tp: 2390,
            fp: 3439,
            tn: 28556,
            fn: 2391,
          },
        ],
      },
      official_valid_evaluation: {
        split_name: 'official_valid',
        num_samples: 202,
        total_known_labels: 2828,
        total_uncertain_labels: 0,
        unavailable_roc_classes: ['Fracture'],
        mean_latency_ms: 77.81,
        median_latency_ms: 76.82,
        p95_latency_ms: 87.16,
        single_sample_latency_ms: 90.0,
        overall: {
          macro_roc_auc: 0.8516,
          micro_roc_auc: 0.8611,
          weighted_roc_auc: 0.8233,
          macro_average_precision: 0.5579,
          macro_f1: 0.4294,
          micro_f1: 0.6394,
          weighted_f1: 0.6088,
          macro_precision: 0.4802,
          micro_precision: 0.6741,
          macro_sensitivity: 0.457,
          micro_sensitivity: 0.6081,
          macro_specificity: 0.9008,
          label_wise_binary_accuracy: 0.8441,
          hamming_loss_known: 0.1559,
          exact_match_ratio_known_labels: 0.1287,
        },
        per_class: [
          {
            disease_label: 'Fracture',
            threshold: 0.17,
            auroc: null,
            average_precision: null,
            precision: 0,
            recall_sensitivity: 0,
            specificity: 1,
            f1_score: 0,
            accuracy: 1,
            support_positive: 0,
            support_negative: 202,
            support_uncertain: 0,
            prevalence_known: 0,
            tp: 0,
            fp: 0,
            tn: 202,
            fn: 0,
          },
        ],
      },
    },
    {
      architecture: 'swin_t',
      display_name: 'Swin-Tiny',
      model_version: 'swin_t-cxr-vswin-t-cxr-v1.0',
      checkpoint_relative_path: 'backend/ml/checkpoints/swin_t_full_unweighted.pt',
      checkpoint_sha256: 'CA603A82AA43818A9DEA6708A9281CAAC7793A1E11542B8DF9C4D45929A97965',
      provenance_verified: true,
      training_dataset: 'CheXpert-v1.0-small',
      uncertainty_policy: 'U-Ignore',
      pos_weight_mode: 'none',
      best_epoch: 8,
      best_dev_loss: 0.308257,
      training_duration_s: 11606.19,
      total_parameters: 27530120,
      trainable_parameters: 27530120,
      precision: 'fp32',
      device: 'cpu',
      training_config_summary: 'Swin-Tiny AdamW lr=5e-5, Epoch 8.',
      training_history: [
        {
          epoch: 1,
          train_loss: 0.3436,
          dev_loss: 0.3321,
          dev_macro_auroc: 0.6828,
          dev_macro_f1: 0.1659,
          lr: 0.00005,
          train_known_labels: 2044054,
          dev_known_labels: 510237,
          epoch_duration_s: 1663.77,
          peak_cuda_memory_mb: 1486.09,
        },
        {
          epoch: 8,
          train_loss: 0.3092,
          dev_loss: 0.3083,
          dev_macro_auroc: 0.746,
          dev_macro_f1: 0.2434,
          lr: 0.00005,
          train_known_labels: 2044054,
          dev_known_labels: 510237,
          epoch_duration_s: 1400.7,
          peak_cuda_memory_mb: 1699.19,
        },
      ],
      dev_evaluation: {
        split_name: 'dev',
        num_samples: 38132,
        total_known_labels: 510237,
        total_uncertain_labels: 23611,
        unavailable_roc_classes: [],
        mean_latency_ms: 104.87,
        median_latency_ms: 104.89,
        p95_latency_ms: 109.34,
        single_sample_latency_ms: 102.55,
        overall: {
          macro_roc_auc: 0.746,
          micro_roc_auc: 0.8815,
          weighted_roc_auc: 0.7628,
          macro_average_precision: 0.3466,
          macro_f1: 0.3663,
          micro_f1: 0.6015,
          weighted_f1: 0.6027,
          macro_precision: 0.3308,
          micro_precision: 0.5049,
          macro_sensitivity: 0.4572,
          micro_sensitivity: 0.7437,
          macro_specificity: 0.795,
          label_wise_binary_accuracy: 0.8233,
          hamming_loss_known: 0.1767,
          exact_match_ratio_known_labels: 0.0738,
        },
        per_class: [
          {
            disease_label: 'Cardiomegaly',
            threshold: 0.21,
            auroc: 0.78,
            average_precision: 0.35,
            precision: 0.36,
            recall_sensitivity: 0.45,
            specificity: 0.85,
            f1_score: 0.4,
            accuracy: 0.8,
            support_positive: 4781,
            support_negative: 31995,
            support_uncertain: 1356,
            prevalence_known: 0.13,
            tp: 2150,
            fp: 3822,
            tn: 28173,
            fn: 2631,
          },
        ],
      },
      official_valid_evaluation: {
        split_name: 'official_valid',
        num_samples: 202,
        total_known_labels: 2828,
        total_uncertain_labels: 0,
        unavailable_roc_classes: ['Fracture'],
        mean_latency_ms: 106.44,
        median_latency_ms: 105.74,
        p95_latency_ms: 116.43,
        single_sample_latency_ms: 105.0,
        overall: {
          macro_roc_auc: 0.719,
          micro_roc_auc: 0.8178,
          weighted_roc_auc: 0.7697,
          macro_average_precision: 0.477,
          macro_f1: 0.359,
          micro_f1: 0.5909,
          weighted_f1: 0.5406,
          macro_precision: 0.385,
          micro_precision: 0.5877,
          macro_sensitivity: 0.4024,
          micro_sensitivity: 0.5941,
          macro_specificity: 0.8494,
          label_wise_binary_accuracy: 0.8129,
          hamming_loss_known: 0.1871,
          exact_match_ratio_known_labels: 0.0842,
        },
        per_class: [
          {
            disease_label: 'Fracture',
            threshold: 0.1,
            auroc: null,
            average_precision: null,
            precision: 0,
            recall_sensitivity: 0,
            specificity: 1,
            f1_score: 0,
            accuracy: 1,
            support_positive: 0,
            support_negative: 202,
            support_uncertain: 0,
            prevalence_known: 0,
            tp: 0,
            fp: 0,
            tn: 202,
            fn: 0,
          },
        ],
      },
    },
  ],
  bootstrap: {
    bootstrap_replicates: 5000,
    seed: 42,
    resampling_unit: 'patient',
    unique_patients: 200,
    images: 202,
    aggregate_results: [
      {
        metric: 'Macro AUROC',
        densenet_observed: 0.851561,
        swin_observed: 0.718961,
        observed_delta: 0.1326,
        delta_bootstrap_mean: 0.109912,
        delta_ci_95_lower: 0.048764,
        delta_ci_95_upper: 0.157106,
        valid_replicates: 5000,
      },
      {
        metric: 'Macro F1',
        densenet_observed: 0.429419,
        swin_observed: 0.358962,
        observed_delta: 0.070456,
        delta_bootstrap_mean: 0.06936,
        delta_ci_95_lower: 0.034019,
        delta_ci_95_upper: 0.108669,
        valid_replicates: 5000,
      },
    ],
    per_disease_results: [
      {
        disease_label: 'Cardiomegaly',
        metric: 'AUROC',
        densenet_observed: 0.827206,
        swin_observed: 0.817736,
        observed_delta: 0.00947,
        delta_ci_95_lower: -0.042325,
        delta_ci_95_upper: 0.062442,
        valid_replicates: 5000,
      },
    ],
  },
  plots: [
    {
      key: 'densenet_roc_curves',
      title: 'DenseNet-121 Official Validation ROC Curves',
      description: 'ROC curves',
      model_scope: 'densenet121',
      available: true,
      image_url: '/api/v1/models/research-plots/densenet_roc_curves',
    },
  ],
  comparison_disclosures: [
    'Non-controlled empirical comparison: Epoch 4 vs Epoch 8 and different LR.',
  ],
  limitations: ['Small official validation cohort (202 images from 200 patients).'],
  manuscript: {
    title: 'IEEE Research Manuscript',
    status: 'In preparation — not yet finalized or published',
    available: false,
    url: null,
    notes: 'Link will be added once finalized.',
  },
  clinical_disclaimer: 'Clinical decision support prototype only.',
}

describe('Phase 3 Multi-Model, Comparison, Research & Model Info Pages', () => {
  beforeEach(() => {
    vi.restoreAllMocks()
    if (typeof URL.createObjectURL !== 'function') {
      Object.defineProperty(URL, 'createObjectURL', {
        writable: true,
        value: vi.fn(() => 'blob:mock-preview'),
      })
    }
    if (typeof URL.revokeObjectURL !== 'function') {
      Object.defineProperty(URL, 'revokeObjectURL', {
        writable: true,
        value: vi.fn(),
      })
    }
  })

  it('renders ModelComparisonPage with disclosures, split toggle, and bootstrap CIs', async () => {
    const user = userEvent.setup()
    vi.spyOn(apiClient, 'getResearchSummary').mockResolvedValue(mockResearchSummary)

    render(
      <MemoryRouter>
        <ModelComparisonPage />
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('comparison-disclosure-banner')).toHaveTextContent(
      /Non-controlled empirical comparison/i,
    )
    expect(screen.getByTestId('comparison-card-densenet121')).toHaveTextContent('0.8516')
    expect(screen.getByTestId('comparison-card-swin_t')).toHaveTextContent('0.7190')
    expect(screen.getByTestId('bootstrap-forest-chart')).toHaveTextContent('+0.132600')
    expect(screen.getByTestId('per-disease-comparison-table')).toHaveTextContent('Fracture')

    await user.click(screen.getByTestId('tab-dev-split'))
    expect(screen.getByText(/Patient-Disjoint Development Split/i)).toBeInTheDocument()
    expect(screen.getByTestId('model-comparison-chart')).toHaveTextContent('0.8073')
  })

  it('renders ResearchStatisticsPage dataset counts, plots, and unpublished manuscript state', async () => {
    vi.spyOn(apiClient, 'getResearchSummary').mockResolvedValue(mockResearchSummary)

    render(
      <MemoryRouter>
        <ResearchStatisticsPage />
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('dataset-stats-section')).toHaveTextContent('152,895')
    expect(screen.getByTestId('class-imbalance-chart')).toHaveTextContent('Cardiomegaly')
    expect(screen.getByTestId('research-plot-densenet_roc_curves')).toBeInTheDocument()
    expect(screen.getByTestId('manuscript-section')).toHaveTextContent(
      /In preparation — not yet finalized/i,
    )
  })

  it('renders ModelInfoPage parameter counts, Grad-CAM layers, and thresholds', async () => {
    vi.spyOn(apiClient, 'getModelsStatus').mockResolvedValue({
      primary_model: mockDenseStatus,
      comparison_model: mockSwinStatus,
    })
    vi.spyOn(apiClient, 'getResearchSummary').mockResolvedValue(mockResearchSummary)

    render(
      <MemoryRouter>
        <ModelInfoPage />
      </MemoryRouter>,
    )

    expect(await screen.findByTestId('model-info-card-densenet121')).toHaveTextContent('6,968,206')
    expect(screen.getByTestId('model-info-card-densenet121')).toHaveTextContent(
      'features.norm5_post_relu',
    )
    expect(screen.getByTestId('model-info-card-swin_t')).toHaveTextContent('27,530,120')
    expect(screen.getByTestId('model-info-card-swin_t')).toHaveTextContent(
      'backbone.features_norm_permuted',
    )
  })

  it('supports Swin selection and side-by-side comparison on XrayUploadPage', async () => {
    const user = userEvent.setup()
    const patient: Patient = {
      id: 'p-1',
      mrn: 'SYN-1',
      full_name: 'Patient One',
      date_of_birth: '1980-01-01',
      sex: 'M',
      contact_phone: null,
      contact_email: null,
      clinical_notes: null,
      created_by_id: 'u-1',
      created_at: '2026-12-13T00:00:00Z',
      updated_at: '2026-12-13T00:00:00Z',
    }
    const xray: XrayImage = {
      id: 'x-9',
      patient_id: 'p-1',
      uploaded_by_id: 'u-1',
      original_filename: 'cxr.png',
      content_type: 'image/png',
      file_format: 'PNG',
      file_size_bytes: 1024,
      sha256_checksum: 'deadbeef',
      width: 256,
      height: 256,
      color_mode: 'L',
      modality: 'DX',
      view_position: 'PA',
      clinical_indication: null,
      study_date: null,
      validation_status: 'VALID',
      image_url: '/api/v1/xrays/x-9/file',
      created_at: '2026-12-13T00:00:00Z',
    }
    const basePred = (id: string, modelName: string, version: string): Prediction => ({
      id,
      xray_image_id: 'x-9',
      patient_id: 'p-1',
      requested_by_id: 'u-1',
      status: 'COMPLETED',
      model_name: modelName,
      model_version: version,
      runtime_mode: 'strict',
      is_mock_or_test_mode: false,
      is_trained_model: true,
      inference_time_ms: 80,
      summary_text: 'Summary',
      error_message: null,
      disclaimer: 'Decision support only.',
      results: [
        {
          id: `${id}-r1`,
          disease_label: 'Cardiomegaly',
          probability: 0.41,
          threshold: 0.26,
          is_positive: true,
          rank: 1,
        },
      ],
      created_at: '2026-12-13T00:00:00Z',
      completed_at: '2026-12-13T00:00:01Z',
    })
    const cmpResp: PredictionCompareResponse = {
      xray_image_id: 'x-9',
      patient_id: 'p-1',
      densenet121: {
        architecture: 'densenet121',
        available: true,
        status_code: 'TRAINED_CHECKPOINT_READY',
        message: 'Ready',
        prediction: basePred('pred-d', 'DenseNet-121', 'densenet121-cxr-v2.1.0-full-unweighted'),
      },
      swin_t: {
        architecture: 'swin_t',
        available: true,
        status_code: 'TRAINED_CHECKPOINT_READY',
        message: 'Ready',
        prediction: basePred('pred-s', 'Swin Transformer (swin_t)', 'swin_t-cxr-vswin-t-cxr-v1.0'),
      },
      top_agreement: true,
      positive_label_overlap: ['Cardiomegaly'],
      disclaimer: 'Decision support only.',
    }

    vi.spyOn(apiClient, 'listPatients').mockResolvedValue({
      items: [patient],
      total: 1,
      page: 1,
      page_size: 100,
      total_pages: 1,
    })
    vi.spyOn(apiClient, 'getModelsStatus').mockResolvedValue({
      primary_model: mockDenseStatus,
      comparison_model: mockSwinStatus,
    })
    vi.spyOn(apiClient, 'uploadXray').mockResolvedValue(xray)
    const compareSpy = vi.spyOn(apiClient, 'comparePredictions').mockResolvedValue(cmpResp)

    render(
      <MemoryRouter initialEntries={['/upload']}>
        <Routes>
          <Route path="/upload" element={<XrayUploadPage />} />
        </Routes>
      </MemoryRouter>,
    )

    await screen.findByText(/Patient One/i)
    await user.click(screen.getByTestId('select-model-compare'))

    const file = new File([new Uint8Array([137, 80, 78, 71])], 'cxr.png', { type: 'image/png' })
    await user.upload(screen.getByTestId('xray-file-input'), file)
    await user.click(screen.getByTestId('upload-submit-button'))

    expect(await screen.findByTestId('upload-success-banner')).toBeInTheDocument()
    await user.click(screen.getByTestId('start-analysis-button'))

    await waitFor(() => expect(compareSpy).toHaveBeenCalledWith('x-9'))
    expect(await screen.findByTestId('dual-comparison-results')).toHaveTextContent(
      /Shared Positive: Cardiomegaly/i,
    )
  })
})
