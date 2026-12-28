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
  getCleanedRecordImageUrl: (runId, recId, expId) =>
    `/api/image-analysis/${runId}/cleaned/records/${recId}/image${expId ? `?export_id=${expId}` : ''}`,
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

  it('supports approving Pad/Crop dimension corrections, applying them, showing Before/After evidence, and surfacing processing errors', async () => {
    const dimIssue = {
      id: 502,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      agent_name: 'Image Format Agent',
      issue_category: 'image_format',
      issue_type: 'inconsistent_dimensions',
      severity: 'low',
      record_id: 'img_2',
      row_number: 2,
      image_path: 'wide.png',
      observed_value: '240x80',
      thumbnail_url: '/api/image-datasets/3/records/img_2/thumbnail',
      explanation: "Image 'wide.png' has dimensions 240x80, differing from standard 640x427.",
      details: { observed_dimensions: '240x80', target_width: 640, target_height: 427 },
      created_at: '2026-12-24T10:00:00Z',
    };
    const dimSuggPending = {
      id: 802,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      issue_id: 502,
      agent_name: 'Image Correction Agent',
      issue_category: 'image_format',
      issue_type: 'inconsistent_dimensions',
      severity: 'low',
      record_id: 'img_2',
      row_number: 2,
      image_path: 'wide.png',
      original_value: '240x80',
      suggested_value: '640x427',
      recommended_action: 'normalize_dimensions',
      reasoning: 'Resizes cleaned copy while preserving aspect ratio.',
      evidence: {},
      expected_impact: 'Standardizes dimensions cleanly.',
      confidence: 0.8,
      requires_manual_review: true,
      status: 'pending',
      created_at: '2026-12-24T10:00:00Z',
    };
    const dimSuggApplied = {
      ...dimSuggPending,
      status: 'applied',
      evidence: {
        processing_result: {
          processing_status: 'applied',
          correction_method: 'Aspect-preserving LANCZOS resize + letterbox padding to 640x427',
          before_dimensions: '240x80',
          after_dimensions: '640x427',
          original_image_url: '/api/image-datasets/3/records/img_2/thumbnail?full=true',
          cleaned_image_url: '/api/image-analysis/10/cleaned/records/img_2/image?export_id=1',
        },
      },
    };

    const appliedResults = {
      ...BASE_RESULTS,
      overview: { ...BASE_RESULTS.overview, image_format_count: 1, total_issues: 1 },
      issues: [dimIssue],
      suggestions: [dimSuggApplied],
      suggestion_counts: { total: 1, pending: 0, approved: 0, rejected: 0, applied: 1 },
      cleaned_exports: [{ id: 1, filename: 'cleaned_v1_sample.zip', file_size: 2048, applied_corrections_count: 1 }],
    };

    let applied = false;
    mockGetResults.mockImplementation(async () =>
      applied
        ? appliedResults
        : {
            ...BASE_RESULTS,
            overview: { ...BASE_RESULTS.overview, image_format_count: 1, total_issues: 1 },
            issues: [dimIssue],
            suggestions: [{ ...dimSuggPending, status: 'approved' }],
            suggestion_counts: { total: 1, pending: 0, approved: 1, rejected: 0, applied: 0 },
          }
    );
    mockApply.mockImplementation(async () => {
      applied = true;
      return { message: 'Applied 1 correction(s).' };
    });

    render(
      <MemoryRouter initialEntries={['/image-analysis/10']}>
        <Routes>
          <Route path="/image-analysis/:runId" element={<ImageAnalysisDashboardPage />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Apply Corrections \(1\)/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole('button', { name: /Format & Dimensions/i }));
    await waitFor(() => {
      expect(screen.getByText('inconsistent_dimensions')).toBeInTheDocument();
    });
    expect(screen.getByRole('button', { name: /Approve \(Center Crop\)/i })).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Apply Corrections \(1\)/i }));
    await waitFor(() => {
      expect(mockApply).toHaveBeenCalledWith('10');
    });

    await waitFor(() => {
      expect(screen.getByText(/Resolution: 240x80 → 640x427/i)).toBeInTheDocument();
    });
    expect(screen.getByText(/Processing: applied/i)).toBeInTheDocument();
    expect(screen.getByTestId('auth-img-Enhanced wide.png')).toBeInTheDocument();
    expect(screen.getByText(/Aspect-preserving LANCZOS resize/i)).toBeInTheDocument();
  });

  it('recommends sharpen_image (not replace_url) for URL blurry_image, allows method selection, and renders before/after metrics', async () => {
    const blurryIssue = {
      id: 601,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      agent_name: 'Image Quality Agent',
      issue_category: 'image_quality',
      issue_type: 'blurry_image',
      severity: 'medium',
      record_id: 'img_blur',
      row_number: 1,
      image_path: 'url_cache/blurry_photo.png',
      observed_value: 'Laplacian variance=18.4',
      thumbnail_url: '/api/image-datasets/3/records/img_blur/thumbnail',
      explanation: 'Image appears blurry (Laplacian variance=18.4 < 80.0).',
      details: {
        is_url_record: true,
        width: 160,
        height: 120,
        blur_score: 18.4,
        noise_level: 12.1,
        contrast_std: 24.5,
      },
      created_at: '2026-12-24T10:00:00Z',
    };

    const blurryPendingSugg = {
      id: 901,
      image_analysis_run_id: 10,
      image_dataset_id: 3,
      issue_id: 601,
      agent_name: 'Image Correction Agent',
      issue_category: 'image_quality',
      issue_type: 'blurry_image',
      severity: 'medium',
      record_id: 'img_blur',
      row_number: 1,
      image_path: 'url_cache/blurry_photo.png',
      original_value: 'Laplacian variance=18.4',
      suggested_value: 'Controlled UnsharpMask (Balanced)',
      recommended_action: 'sharpen_image',
      reasoning: 'Applies controlled unsharp masking.',
      evidence: {
        reference_values: { is_url_record: true },
        available_methods: [
          { key: 'Controlled UnsharpMask (Balanced)', label: 'Controlled UnsharpMask (Recommended)' },
          { key: 'Edge Detail Enhancement', label: 'Edge Detail Enhancement' },
        ],
        available_actions: [
          { key: 'sharpen_image', label: 'Sharpen Image' },
          { key: 'enhance_contrast', label: 'Boost Edge Contrast' },
          { key: 'replace_url', label: 'Optional: Replace URL' },
        ],
      },
      expected_impact: 'Sharpens soft edges.',
      confidence: 0.66,
      requires_manual_review: true,
      status: 'pending',
      created_at: '2026-12-24T10:00:00Z',
    };

    const blurryAppliedSugg = {
      ...blurryPendingSugg,
      status: 'applied',
      edited_value: 'Edge Detail Enhancement',
      evidence: {
        ...blurryPendingSugg.evidence,
        processing_result: {
          processing_status: 'applied',
          correction_method: 'Edge-detail blend + controlled UnsharpMask (radius=1.2, percent=151%)',
          before_dimensions: '160x120',
          after_dimensions: '160x120',
          before_metrics: { blur_score: 18.4, noise_level: 12.1, contrast_std: 24.5 },
          after_metrics: { blur_score: 72.8, noise_level: 12.4, contrast_std: 29.8 },
          original_image_url: '/api/image-datasets/3/records/img_blur/thumbnail?full=true',
          cleaned_image_url: '/api/image-analysis/10/cleaned/records/img_blur/image?export_id=1',
        },
      },
    };

    let state = 'pending';
    mockGetResults.mockImplementation(async () => ({
      ...BASE_RESULTS,
      overview: { ...BASE_RESULTS.overview, missing_image_count: 0, image_quality_count: 1, total_issues: 1 },
      issues: [blurryIssue],
      suggestions: [
        state === 'applied'
          ? blurryAppliedSugg
          : state === 'approved'
          ? { ...blurryPendingSugg, status: 'approved', edited_value: 'Edge Detail Enhancement' }
          : blurryPendingSugg,
      ],
      suggestion_counts:
        state === 'applied'
          ? { total: 1, pending: 0, approved: 0, rejected: 0, applied: 1 }
          : state === 'approved'
          ? { total: 1, pending: 0, approved: 1, rejected: 0, applied: 0 }
          : { total: 1, pending: 1, approved: 0, rejected: 0, applied: 0 },
    }));
    mockDecide.mockImplementation(async () => {
      state = 'approved';
      return { message: 'Approved', suggestion: { ...blurryPendingSugg, status: 'approved' } };
    });
    mockApply.mockImplementation(async () => {
      state = 'applied';
      return { message: 'Applied 1 correction(s).' };
    });

    render(
      <MemoryRouter initialEntries={['/image-analysis/10']}>
        <Routes>
          <Route path="/image-analysis/:runId" element={<ImageAnalysisDashboardPage />} />
        </Routes>
      </MemoryRouter>
    );

    fireEvent.click(await screen.findByRole('button', { name: /Image Quality/i }));
    await waitFor(() => {
      expect(screen.getByText('blurry_image')).toBeInTheDocument();
    });

    // Strategy shows sharpening (NOT replace_url) and user can select enhancement method
    expect(screen.getByText(/Strategy: Controlled UnsharpMask \(Balanced\)/i)).toBeInTheDocument();
    const select = screen.getByLabelText(/Enhancement Method:/i);
    fireEvent.change(select, { target: { value: 'Edge Detail Enhancement' } });

    fireEvent.click(screen.getByRole('button', { name: /^Approve$/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        901,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'sharpen_image',
          edited_value: 'Edge Detail Enhancement',
        })
      );
    });

    // Click Apply Corrections (1) -> triggers enhancement and renders side-by-side Original & Enhanced + metrics
    fireEvent.click(await screen.findByRole('button', { name: /Apply Corrections \(1\)/i }));
    await waitFor(() => {
      expect(mockApply).toHaveBeenCalledWith('10');
    });
    await waitFor(() => {
      expect(screen.getByTestId('auth-img-Enhanced url_cache/blurry_photo.png')).toBeInTheDocument();
    });
    expect(screen.getByText(/Sharpness: 18.4 → 72.8/i)).toBeInTheDocument();
    expect(screen.getByText(/Noise: 12.1 → 12.4/i)).toBeInTheDocument();
    expect(screen.getByText(/Contrast: 24.5 → 29.8/i)).toBeInTheDocument();
  });

  it('surfaces processing failure error banner when applyImageCorrections fails', async () => {
    mockGetResults.mockResolvedValue({
      ...BASE_RESULTS,
      suggestion_counts: { total: 1, pending: 0, approved: 1, rejected: 0, applied: 0 },
      suggestions: [{ ...BASE_RESULTS.suggestions[0], recommended_action: 'sharpen_image', status: 'approved' }],
    });
    mockApply.mockRejectedValue({
      response: { data: { detail: 'Image correction processing failed: missing source file' } },
    });

    render(
      <MemoryRouter initialEntries={['/image-analysis/10']}>
        <Routes>
          <Route path="/image-analysis/:runId" element={<ImageAnalysisDashboardPage />} />
        </Routes>
      </MemoryRouter>
    );

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Apply Corrections \(1\)/i })).toBeInTheDocument();
    });
    fireEvent.click(screen.getByRole('button', { name: /Apply Corrections \(1\)/i }));
    await waitFor(() => {
      expect(screen.getByText(/Image correction processing failed: missing source file/i)).toBeInTheDocument();
    });
  });
});
