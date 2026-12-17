import type {
  DashboardSummary,
  ExplanationArtifact,
  ModelArchitecture,
  ModelStatus,
  PaginatedResponse,
  Patient,
  PatientHistory,
  PatientSex,
  Prediction,
  PredictionCompareResponse,
  PredictionResultItem,
  PredictionStatusPayload,
  Report,
  ResearchSummary,
  ReviewDecision,
  TokenResponse,
  User,
  XrayImage,
} from '../types/api'

const ACCESS_TOKEN_KEY = 'cxr_access_token'
const REFRESH_TOKEN_KEY = 'cxr_refresh_token'

export const API_BASE_URL = (
  (import.meta.env.VITE_API_BASE_URL as string | undefined) || ''
).replace(/\/+$/, '')
const API_V1 = `${API_BASE_URL}/api/v1`

export class ApiError extends Error {
  status: number
  errorCode: string

  constructor(message: string, status: number, errorCode = 'API_ERROR') {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.errorCode = errorCode
  }
}

export function getStoredAccessToken(): string | null {
  return window.localStorage.getItem(ACCESS_TOKEN_KEY)
}

export function getStoredRefreshToken(): string | null {
  return window.localStorage.getItem(REFRESH_TOKEN_KEY)
}

export function setStoredTokens(accessToken: string, refreshToken: string): void {
  window.localStorage.setItem(ACCESS_TOKEN_KEY, accessToken)
  window.localStorage.setItem(REFRESH_TOKEN_KEY, refreshToken)
}

export function clearStoredTokens(): void {
  window.localStorage.removeItem(ACCESS_TOKEN_KEY)
  window.localStorage.removeItem(REFRESH_TOKEN_KEY)
}

let onUnauthorizedHandler: (() => void) | null = null
export function setUnauthorizedHandler(handler: () => void): void {
  onUnauthorizedHandler = handler
}

let inflightRefresh: Promise<string | null> | null = null

async function tryRefreshAccessToken(): Promise<string | null> {
  const refreshToken = getStoredRefreshToken()
  if (!refreshToken) return null

  if (!inflightRefresh) {
    inflightRefresh = (async () => {
      try {
        const res = await fetch(`${API_V1}/auth/refresh`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ refresh_token: refreshToken }),
        })
        if (!res.ok) {
          clearStoredTokens()
          return null
        }
        const data = (await res.json()) as TokenResponse
        setStoredTokens(data.access_token, data.refresh_token)
        return data.access_token
      } catch {
        clearStoredTokens()
        return null
      } finally {
        inflightRefresh = null
      }
    })()
  }
  return inflightRefresh
}

async function parseErrorResponse(res: Response): Promise<ApiError> {
  try {
    const body = (await res.json()) as {
      detail?: string
      error_code?: string
      errors?: Array<{ msg?: string; loc?: string[] }>
    }
    if (body.errors && body.errors.length > 0) {
      const details = body.errors.map((e) => e.msg || 'Invalid value').join('; ')
      return new ApiError(details, res.status, body.error_code || 'VALIDATION_ERROR')
    }
    return new ApiError(body.detail || `Request failed (${res.status})`, res.status, body.error_code)
  } catch {
    return new ApiError(`Request failed (${res.status})`, res.status)
  }
}

async function request<T>(
  path: string,
  options: RequestInit = {},
  retryOnAuthFailure = true,
): Promise<T> {
  const token = getStoredAccessToken()
  const headers = new Headers(options.headers || {})
  if (token) {
    headers.set('Authorization', `Bearer ${token}`)
  }
  if (!(options.body instanceof FormData) && options.body && !headers.has('Content-Type')) {
    headers.set('Content-Type', 'application/json')
  }

  const res = await fetch(`${API_V1}${path}`, {
    ...options,
    headers,
  })

  if (res.status === 401 && retryOnAuthFailure && !path.startsWith('/auth/login')) {
    const newAccessToken = await tryRefreshAccessToken()
    if (newAccessToken) {
      return request<T>(path, options, false)
    }
    clearStoredTokens()
    if (onUnauthorizedHandler) {
      onUnauthorizedHandler()
    }
  }

  if (!res.ok) {
    throw await parseErrorResponse(res)
  }

  return (await res.json()) as T
}

export async function fetchAuthenticatedBlobUrl(relativeOrAbsoluteUrl: string): Promise<string> {
  const url = relativeOrAbsoluteUrl.startsWith('http')
    ? relativeOrAbsoluteUrl
    : `${API_BASE_URL}${relativeOrAbsoluteUrl}`

  const doFetch = async (token: string | null) =>
    fetch(url, {
      headers: token ? { Authorization: `Bearer ${token}` } : {},
    })

  let res = await doFetch(getStoredAccessToken())
  if (res.status === 401) {
    const refreshed = await tryRefreshAccessToken()
    if (refreshed) {
      res = await doFetch(refreshed)
    } else {
      clearStoredTokens()
      if (onUnauthorizedHandler) onUnauthorizedHandler()
    }
  }
  if (!res.ok) {
    throw await parseErrorResponse(res)
  }
  const blob = await res.blob()
  return URL.createObjectURL(blob)
}

export const apiClient = {
  // Auth
  login: async (email: string, password: string): Promise<TokenResponse> => {
    const data = await request<TokenResponse>(
      '/auth/login',
      {
        method: 'POST',
        body: JSON.stringify({ email, password }),
      },
      false,
    )
    setStoredTokens(data.access_token, data.refresh_token)
    return data
  },

  logout: async (): Promise<void> => {
    const refreshToken = getStoredRefreshToken()
    try {
      await request<{ message: string }>(
        '/auth/logout',
        {
          method: 'POST',
          body: JSON.stringify({ refresh_token: refreshToken }),
        },
        false,
      )
    } finally {
      clearStoredTokens()
    }
  },

  me: (): Promise<User> => request<User>('/auth/me'),

  // Dashboard & Models
  getDashboardSummary: (): Promise<DashboardSummary> =>
    request<DashboardSummary>('/dashboard/summary'),

  getModelsStatus: (): Promise<{ primary_model: ModelStatus; comparison_model: ModelStatus }> =>
    request<{ primary_model: ModelStatus; comparison_model: ModelStatus }>('/models/status'),

  getResearchSummary: (): Promise<ResearchSummary> =>
    request<ResearchSummary>('/models/research-summary'),

  // Patients
  listPatients: (query = '', page = 1, pageSize = 20): Promise<PaginatedResponse<Patient>> => {
    const params = new URLSearchParams({
      page: String(page),
      page_size: String(pageSize),
    })
    if (query.trim()) {
      params.set('q', query.trim())
    }
    return request<PaginatedResponse<Patient>>(`/patients?${params.toString()}`)
  },

  createPatient: (payload: {
    mrn: string
    full_name: string
    date_of_birth: string
    sex: PatientSex
    contact_phone?: string
    contact_email?: string
    clinical_notes?: string
  }): Promise<Patient> =>
    request<Patient>('/patients', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),

  getPatient: (patientId: string): Promise<Patient> =>
    request<Patient>(`/patients/${patientId}`),

  updatePatient: (
    patientId: string,
    payload: {
      full_name?: string
      date_of_birth?: string
      sex?: PatientSex
      contact_phone?: string | null
      contact_email?: string | null
      clinical_notes?: string | null
    },
  ): Promise<Patient> =>
    request<Patient>(`/patients/${patientId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),

  getPatientHistory: (patientId: string): Promise<PatientHistory> =>
    request<PatientHistory>(`/patients/${patientId}/history`),

  // X-rays
  uploadXray: (
    params: {
      patientId: string
      file: File
      viewPosition?: string
      clinicalIndication?: string
      studyDate?: string
    },
    onProgress?: (percent: number) => void,
  ): Promise<XrayImage> => {
    return new Promise((resolve, reject) => {
      const formData = new FormData()
      formData.append('patient_id', params.patientId)
      formData.append('file', params.file)
      if (params.viewPosition?.trim()) {
        formData.append('view_position', params.viewPosition.trim())
      }
      if (params.clinicalIndication?.trim()) {
        formData.append('clinical_indication', params.clinicalIndication.trim())
      }
      if (params.studyDate?.trim()) {
        formData.append('study_date', params.studyDate.trim())
      }

      const xhr = new XMLHttpRequest()
      xhr.open('POST', `${API_V1}/xrays/upload`, true)
      const token = getStoredAccessToken()
      if (token) {
        xhr.setRequestHeader('Authorization', `Bearer ${token}`)
      }

      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable && onProgress) {
          onProgress(Math.round((event.loaded / event.total) * 100))
        }
      }

      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          try {
            resolve(JSON.parse(xhr.responseText) as XrayImage)
          } catch {
            reject(new ApiError('Invalid server response after upload.', xhr.status))
          }
          return
        }
        try {
          const parsed = JSON.parse(xhr.responseText) as { detail?: string; error_code?: string }
          reject(
            new ApiError(
              parsed.detail || `Upload failed (${xhr.status})`,
              xhr.status,
              parsed.error_code,
            ),
          )
        } catch {
          reject(new ApiError(`Upload failed (${xhr.status})`, xhr.status))
        }
      }

      xhr.onerror = () => {
        reject(new ApiError('Network error while uploading chest X-ray.', 0))
      }

      xhr.send(formData)
    })
  },

  getXray: (xrayId: string): Promise<XrayImage> => request<XrayImage>(`/xrays/${xrayId}`),

  // Predictions
  createPrediction: (
    xrayImageId: string,
    modelArchitecture: ModelArchitecture = 'densenet121',
  ): Promise<Prediction> =>
    request<Prediction>('/predictions', {
      method: 'POST',
      body: JSON.stringify({
        xray_image_id: xrayImageId,
        model_architecture: modelArchitecture,
      }),
    }),

  comparePredictions: (xrayImageId: string): Promise<PredictionCompareResponse> =>
    request<PredictionCompareResponse>('/predictions/compare', {
      method: 'POST',
      body: JSON.stringify({ xray_image_id: xrayImageId }),
    }),

  getPrediction: (predictionId: string): Promise<Prediction> =>
    request<Prediction>(`/predictions/${predictionId}`),

  getPredictionStatus: (predictionId: string): Promise<PredictionStatusPayload> =>
    request<PredictionStatusPayload>(`/predictions/${predictionId}/status`),

  getPredictionResults: (predictionId: string): Promise<PredictionResultItem[]> =>
    request<PredictionResultItem[]>(`/predictions/${predictionId}/results`),

  // Explainability
  createExplanation: (
    predictionId: string,
    diseaseLabel: string,
    forceRegenerate = false,
  ): Promise<ExplanationArtifact> =>
    request<ExplanationArtifact>(`/predictions/${predictionId}/explanations`, {
      method: 'POST',
      body: JSON.stringify({ disease_label: diseaseLabel, force_regenerate: forceRegenerate }),
    }),

  listExplanations: (predictionId: string): Promise<ExplanationArtifact[]> =>
    request<ExplanationArtifact[]>(`/predictions/${predictionId}/explanations`),

  // Reports
  createReport: (predictionId: string, title?: string): Promise<Report> =>
    request<Report>(`/predictions/${predictionId}/reports`, {
      method: 'POST',
      body: JSON.stringify(title ? { title } : {}),
    }),

  getReport: (reportId: string): Promise<Report> => request<Report>(`/reports/${reportId}`),

  updateReport: (
    reportId: string,
    payload: { title?: string; professional_observations: string },
  ): Promise<Report> =>
    request<Report>(`/reports/${reportId}`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    }),

  reviewReport: (
    reportId: string,
    payload: { decision: ReviewDecision; comments?: string },
  ): Promise<Report> =>
    request<Report>(`/reports/${reportId}/review`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
}
