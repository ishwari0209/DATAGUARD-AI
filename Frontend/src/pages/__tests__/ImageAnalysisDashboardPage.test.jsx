import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import ImageAnalysisDashboardPage from '../ImageAnalysisDashboardPage';

const mockGetStatus = vi.fn();
const mockGetResults = vi.fn();
const mockGetHistory = vi.fn();
const mockDecide = vi.fn();
const mockReplace = vi.fn();
const mockApply = vi.fn();
const mockUndo = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
}));

vi.mock('../../components/common/AuthorizedImage', () => ({
  default: ({ alt }) => <div data-testid={`auth-img-${alt}`}>{alt}</div>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));

vi.mock('../../services/imageDatasetService', () => ({
  getImageAnalysisStatus: (...args) => mockGetStatus(...args),
  getImageAnalysisResults: (...args) => mockGetResults(...args),
  getImageCorrectionHistory: (...args) => mockGetHistory(...args),
  decideImageSuggestion: (...args) => mockDecide(...args),
  uploadReplacementImage: (...args) => mockReplace(...args),
  bulkDecideImageSuggestions: vi.fn(),
  applyImageCorrections: (...args) => mockApply(...args),
  undoImageCorrections: (...args) => mockUndo(...args),
  downloadCleanedImageDataset: vi.fn(),
}));

const BASE_RESULTS = {
  run: { id: 10, image_dataset_id: 3, dataset_mode: 'image', status: 'completed', current_stage: 'completed', total_records: 4, total_images: 4, total_issues: 2, agent_states: {}, summary_report: {}, created_at: '2026-12-24T10:00:00Z', started_at: '2026-12-24T10:00:00Z' },
  dataset: { id: 3, user_id: 1, filename: 'sample.zip', source_type: 'zip', dataset_mode: 'image', file_type: 'zip', file_size: 4096, total_images: 4, total_records: 4, corrupted_images: 1, missing_images: 0, available_columns: [], image_stats: {}, created_at: '2026-12-24T10:00:00Z' },
  overview: {
    dataset_mode: 'image',
    total_records: 4,
    total_images: 4,
    readable_images: 3,
    total_issues: 2,
    missing_image_count: 1,
    duplicate_image_count: 1,
    exact_duplicate_count: 0,
    near_duplicate_count: 1,
    image_label_conflict_count: 0,
    image_quality_count: 0,
    image_format_count: 0,
    image_label_count: 0,
  },
  issues: [
    {
      id: 501,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      agent_name: 'Missing Image Agent',
      issue_category: 'missing_image',
      issue_type: 'corrupted_image',
      severity: 'high',
      record_id: 'img_1',
      row_number: 1,
      image_path: 'bad.png',
      explanation: 'Corrupted image file header.',
      details: {},
      created_at: '2026-12-24T10:00:00Z',
    },
  ],
  total_filtered_issues: 1,
  page: 1,
  page_size: 15,
  total_pages: 1,
  suggestions: [
    {
      id: 801,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      issue_id: 501,
      agent_name: 'Image Correction Agent',
      issue_category: 'missing_image',
      issue_type: 'corrupted_image',
      severity: 'high',
      record_id: 'img_1',
      row_number: 1,
      image_path: 'bad.png',
      recommended_action: 'replace_image',
      reasoning: 'Replace corrupted image or remove row.',
      evidence: {},
      expected_impact: 'Restores completeness.',
      confidence: 0.85,
      requires_manual_review: true,
      status: 'pending',
      created_at: '2026-12-24T10:00:00Z',
    },
  ],
  suggestion_counts: { total: 1, pending: 1, approved: 0, rejected: 0, applied: 0 },
  cleaned_exports: [],
  quality_evaluation: {
    before: {
      overall_score: 72.5,
      completeness_score: 75.0,
      uniqueness_score: 66.7,
      validity_score: 75.0,
      consistency_score: 75.0,
      total_records: 4,
      readable_images: 3,
      total_issues: 2,
      denominators: { completeness: 4, uniqueness: 3, validity: 4, consistency: 3 },
      formula_notes: 'DQS formula notes',
      metric_definitions: {},
    },
    after: null,
    comparison: null,
  },
};

describe('ImageAnalysisDashboardPage before/after score & inline review', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetStatus.mockResolvedValue(BASE_RESULTS.run);
    mockGetResults.mockResolvedValue(BASE_RESULTS);
    mockGetHistory.mockResolvedValue({ run_id: 10, history_batches: [], decision_logs: [], cleaned_exports: [] });
    mockDecide.mockResolvedValue({ message: 'Image suggestion approved.', suggestion: { ...BASE_RESULTS.suggestions[0], status: 'approved' } });
  });

  it('displays before score, hides after score until applied, and triggers Remove Row inline', async () => {
    render(
      <MemoryRouter initialEntries={['/image-analysis/10']}>
        <Routes>
          <Route path="/image-analysis/:runId" element={<ImageAnalysisDashboardPage />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByTestId('image-before-dqs-score')).toHaveTextContent('72.5');
    });
    expect(screen.getByTestId('image-after-dqs-not-evaluated')).toHaveTextContent('After Correction: Not evaluated yet.');
    expect(screen.queryByTestId('image-after-dqs-score')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Remove Row/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(801, expect.objectContaining({
        decision: 'approved',
        selected_action: 'remove_row',
      }));
    });
  });
});
