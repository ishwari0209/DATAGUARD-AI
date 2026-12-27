import React from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { MotionConfig } from 'framer-motion';
import { AuthProvider } from './context/AuthContext';
import { ToastProvider } from './context/ToastContext';
import ProtectedRoute from './components/common/ProtectedRoute';
import LandingPage from './pages/LandingPage';
import LoginPage from './pages/LoginPage';
import SignupPage from './pages/SignupPage';
import ForgotPasswordPage from './pages/ForgotPasswordPage';
import DashboardPage from './pages/DashboardPage';
import DatasetsPage from './pages/DatasetsPage';
import DatasetUploadPage from './pages/DatasetUploadPage';
import DatasetDetailPage from './pages/DatasetDetailPage';
import AnalysisDashboardPage from './pages/AnalysisDashboardPage';
import AnalysisHubPage from './pages/AnalysisHubPage';
import DatasetClassifyPage from './pages/DatasetClassifyPage';
import EvaluationDashboardPage from './pages/EvaluationDashboardPage';
import TextDatasetPreviewPage from './pages/TextDatasetPreviewPage';
import TextAnalysisDashboardPage from './pages/TextAnalysisDashboardPage';
import ImageDatasetPreviewPage from './pages/ImageDatasetPreviewPage';
import ImageAnalysisDashboardPage from './pages/ImageAnalysisDashboardPage';
import AudioDatasetPreviewPage from './pages/AudioDatasetPreviewPage';
import AudioAnalysisDashboardPage from './pages/AudioAnalysisDashboardPage';
import ConversationDatasetPreviewPage from './pages/ConversationDatasetPreviewPage';
import ConversationAnalysisDashboardPage from './pages/ConversationAnalysisDashboardPage';
import ComingSoonPage from './pages/ComingSoonPage';

export default function App() {
  return (
    <MotionConfig reducedMotion="user">
      <BrowserRouter>
        <ToastProvider>
          <AuthProvider>
            <Routes>
              {/* Public Routes */}
              <Route path="/" element={<LandingPage />} />
              <Route path="/login" element={<LoginPage />} />
              <Route path="/signup" element={<SignupPage />} />
              <Route path="/forgot-password" element={<ForgotPasswordPage />} />

              {/* Private Dashboard & Dataset Routes */}
              <Route
                path="/dashboard"
                element={
                  <ProtectedRoute>
                    <DashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/datasets"
                element={
                  <ProtectedRoute>
                    <DatasetsPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/datasets/upload"
                element={
                  <ProtectedRoute>
                    <DatasetUploadPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/datasets/:id"
                element={
                  <ProtectedRoute>
                    <DatasetDetailPage />
                  </ProtectedRoute>
                }
              />

              {/* Phase 2 Multi-Agent Analysis & Corrections Routes */}
              <Route
                path="/datasets/:id/analysis"
                element={
                  <ProtectedRoute>
                    <AnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/analysis/:runId"
                element={
                  <ProtectedRoute>
                    <AnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/analysis"
                element={
                  <ProtectedRoute>
                    <AnalysisHubPage mode="analysis" />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/agents"
                element={
                  <ProtectedRoute>
                    <AnalysisHubPage mode="agents" />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/corrections"
                element={
                  <ProtectedRoute>
                    <AnalysisHubPage mode="corrections" />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/reports"
                element={
                  <ProtectedRoute>
                    <AnalysisHubPage mode="reports" />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/datasets/classify/:pendingId"
                element={
                  <ProtectedRoute>
                    <DatasetClassifyPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/evaluation"
                element={
                  <ProtectedRoute>
                    <EvaluationDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/text-datasets"
                element={<Navigate to="/datasets" replace />}
              />
              <Route
                path="/text-datasets/upload"
                element={<Navigate to="/datasets/upload" replace />}
              />
              <Route
                path="/text-datasets/:id"
                element={
                  <ProtectedRoute>
                    <TextDatasetPreviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/text-analysis/:runId"
                element={
                  <ProtectedRoute>
                    <TextAnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/image-datasets/:id"
                element={
                  <ProtectedRoute>
                    <ImageDatasetPreviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/image-analysis/:runId"
                element={
                  <ProtectedRoute>
                    <ImageAnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/audio-datasets/:id"
                element={
                  <ProtectedRoute>
                    <AudioDatasetPreviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/audio-analysis/:runId"
                element={
                  <ProtectedRoute>
                    <AudioAnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/conversation-datasets/:id"
                element={
                  <ProtectedRoute>
                    <ConversationDatasetPreviewPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/conversation-analysis/:runId"
                element={
                  <ProtectedRoute>
                    <ConversationAnalysisDashboardPage />
                  </ProtectedRoute>
                }
              />
              <Route
                path="/settings"
                element={
                  <ProtectedRoute>
                    <ComingSoonPage
                      title="Workspace Settings"
                      description="Team access controls, custom threshold policies, and notification preferences."
                    />
                  </ProtectedRoute>
                }
              />

              <Route path="*" element={<Navigate to="/" replace />} />
            </Routes>
          </AuthProvider>
        </ToastProvider>
      </BrowserRouter>
    </MotionConfig>
  );
}
