import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom'
import { Layout } from './components/Layout'
import { ProtectedRoute } from './components/ProtectedRoute'
import { AuthProvider } from './context/AuthContext'
import { DashboardPage } from './pages/DashboardPage'
import { ExplainabilityPage } from './pages/ExplainabilityPage'
import { LoginPage } from './pages/LoginPage'
import { ModelComparisonPage } from './pages/ModelComparisonPage'
import { ModelInfoPage } from './pages/ModelInfoPage'
import { NotFoundPage } from './pages/NotFoundPage'
import { PatientDetailsPage } from './pages/PatientDetailsPage'
import { PatientHistoryPage } from './pages/PatientHistoryPage'
import { PatientRegisterPage } from './pages/PatientRegisterPage'
import { PatientsListPage } from './pages/PatientsListPage'
import { PredictionResultsPage } from './pages/PredictionResultsPage'
import { ProfilePage } from './pages/ProfilePage'
import { ReportReviewPage } from './pages/ReportReviewPage'
import { ResearchStatisticsPage } from './pages/ResearchStatisticsPage'
import { XrayUploadPage } from './pages/XrayUploadPage'

export function AppRoutes() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />

      <Route
        path="/"
        element={
          <ProtectedRoute>
            <Layout />
          </ProtectedRoute>
        }
      >
        <Route index element={<Navigate to="/dashboard" replace />} />
        <Route path="dashboard" element={<DashboardPage />} />
        <Route path="patients" element={<PatientsListPage />} />
        <Route path="patients/new" element={<PatientRegisterPage />} />
        <Route path="patients/:id" element={<PatientDetailsPage />} />
        <Route path="patients/:id/history" element={<PatientHistoryPage />} />
        <Route path="upload" element={<XrayUploadPage />} />
        <Route path="predictions/:id" element={<PredictionResultsPage />} />
        <Route path="predictions/:id/explainability" element={<ExplainabilityPage />} />
        <Route path="reports/:id" element={<ReportReviewPage />} />
        <Route path="models/comparison" element={<ModelComparisonPage />} />
        <Route path="models/status" element={<ModelInfoPage />} />
        <Route path="research" element={<ResearchStatisticsPage />} />
        <Route path="profile" element={<ProfilePage />} />
      </Route>

      <Route path="*" element={<NotFoundPage />} />
    </Routes>
  )
}

export default function App() {
  return (
    <BrowserRouter>
      <AuthProvider>
        <AppRoutes />
      </AuthProvider>
    </BrowserRouter>
  )
}
