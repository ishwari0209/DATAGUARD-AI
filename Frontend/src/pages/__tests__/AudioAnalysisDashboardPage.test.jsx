import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import AudioAnalysisDashboardPage from '../AudioAnalysisDashboardPage';

const mockGetStatus = vi.fn();
const mockGetResults = vi.fn();
const mockGetHistory = vi.fn();
const mockDecide = vi.fn();
const mockApply = vi.fn();
const mockUndo = vi.fn();
const mockDownloadReport = vi.fn();
const mockDownloadCleaned = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));

vi.mock('../../services/audioDatasetService', () => ({
  getAudioAnalysisStatus: (...args) => mockGetStatus(...args),
  getAudioAnalysisResults: (...args) => mockGetResults(...args),
  getAudioCorrectionHistory: (...args) => mockGetHistory(...args),
  decideAudioSuggestion: (...args) => mockDecide(...args),
  applyAudioCorrections: (...args) => mockApply(...args),
  undoAudioCorrections: (...args) => mockUndo(...args),
  bulkDecideAudioSuggestions: vi.fn(),
  uploadReplacementAudio: vi.fn(),
  downloadCleanedAudioDataset: (...args) => mockDownloadCleaned(...args),
  downloadAudioQualityReport: (...args) => mockDownloadReport(...args),
  fetchAuthorizedAudioPathBlobUrl: vi.fn().mockResolvedValue('blob:mock-audio'),
}));

const BASE_RESULTS = {
  run: {
    id: 88,
    audio_dataset_id: 21,
    dataset_mode: 'audio',
    status: 'completed',
    current_stage: 'completed',
    agent_states: {},
  },
  dataset: {
    id: 21,
    filename: 'speech_corpus.zip',
    dataset_mode: 'audio',
    file_type: 'zip',
    total_records: 4,
    total_audio_files: 4,
    audio_stats: {
      formats: { WAV: 3, MP3: 1 },
      total_duration_seconds: 8.5,
      avg_duration_seconds: 2.125,
      dominant_format: 'WAV',
    },
  },
  overview: {
    total_records: 4,
    total_audio_files: 4,
    readable_audio_files: 3,
    healthy_records: 1,
    total_issues: 3,
    missing_audio_count: 1,
    duplicate_audio_count: 1,
    exact_duplicate_count: 1,
    near_duplicate_count: 0,
    audio_signal_count: 1,
    audio_metadata_count: 0,
    severity_counts: { high: 2, medium: 1, low: 0 },
    issue_type_counts: { corrupted_audio: 1, exact_audio_duplicate: 1, abnormal_low_volume: 1 },
    dominant_format: 'WAV',
    dominant_sample_rate: 16000,
  },
  issues: [
    {
      id: 201,
      issue_category: 'missing_audio',
      issue_type: 'corrupted_audio',
      severity: 'high',
      record_id: 'aud_1',
      row_number: 1,
      audio_path: 'clips/broken.wav',
      explanation: 'Audio file failed container signature validation.',
      details: { file_size: 12 },
    },
  ],
  suggestions: [
    {
      id: 601,
      issue_id: 201,
      issue_category: 'missing_audio',
      issue_type: 'corrupted_audio',
      severity: 'high',
      record_id: 'aud_1',
      row_number: 1,
      audio_path: 'clips/broken.wav',
      recommended_action: 'replace_audio',
      reasoning: 'Audio file failed container signature validation.',
      evidence: { rule_applied: 'missing_audio:corrupted_audio' },
      expected_impact: 'Restores audio integrity via replacement or removal.',
      confidence: 0.85,
      requires_manual_review: true,
      status: 'pending',
    },
  ],
  suggestion_counts: { total: 1, pending: 1, approved: 0, rejected: 0, applied: 0 },
  cleaned_exports: [],
  total_pages: 1,
  quality_evaluation: {
    before: {
      overall_score: 71.5,
      completeness_score: 75.0,
      uniqueness_score: 66.7,
      validity_score: 75.0,
      consistency_score: 70.0,
      total_records: 4,
      readable_audio_files: 3,
      total_issues: 3,
      formula_notes: 'Audio DQS formula notes',
      denominators: { completeness: 4, uniqueness: 3, validity: 4, consistency: 3 },
    },
    after: null,
    comparison: null,
  },
};

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/audio-analysis/88']}>
      <Routes>
        <Route path="/audio-analysis/:runId" element={<AudioAnalysisDashboardPage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('AudioAnalysisDashboardPage overview, charts, review & reports', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetStatus.mockResolvedValue(BASE_RESULTS.run);
    mockGetResults.mockResolvedValue(BASE_RESULTS);
    mockGetHistory.mockResolvedValue({ history_batches: [], decision_logs: [] });
    mockDecide.mockResolvedValue({ message: 'Audio suggestion approved.', suggestion: { id: 601, status: 'approved' } });
    mockDownloadReport.mockResolvedValue(undefined);
  });

  it('displays Audio DQS before score, charts, issue management, and triggers report download & inline remove', async () => {
    renderPage();

    await waitFor(() => {
      expect(screen.getByTestId('audio-before-dqs-score')).toHaveTextContent('71.5');
    });

    expect(screen.getByTestId('audio-after-dqs-not-evaluated')).toBeInTheDocument();
    expect(screen.getByTestId('audio-charts-section')).toBeInTheDocument();
    expect(screen.getByText('Audio Quality Distribution')).toBeInTheDocument();
    expect(screen.getByText('Issue Categories')).toBeInTheDocument();
    expect(screen.getByText('Audio Formats & Stream Specs')).toBeInTheDocument();
    expect(screen.getByText('Correction Statistics & Progress')).toBeInTheDocument();

    // Trigger JSON quality report download
    fireEvent.click(screen.getByRole('button', { name: /Report \(JSON\)/i }));
    await waitFor(() => {
      expect(mockDownloadReport).toHaveBeenCalledWith('88', 'json');
    });

    // Trigger inline Remove Row action on corrupted audio issue
    fireEvent.click(screen.getByRole('button', { name: /Remove Row/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(601, {
        decision: 'approved',
        selected_action: 'remove_row',
        edited_value: null,
        confirm_destructive: true,
      });
    });
  });

  it('displays After DQS and positive delta when cleaned export has been evaluated', async () => {
    mockGetResults.mockResolvedValue({
      ...BASE_RESULTS,
      cleaned_exports: [{ id: 12, filename: 'cleaned_audio_v1_speech_corpus.zip' }],
      quality_evaluation: {
        ...BASE_RESULTS.quality_evaluation,
        after: {
          overall_score: 96.2,
          completeness_score: 100.0,
          uniqueness_score: 100.0,
          validity_score: 90.0,
          consistency_score: 95.0,
          total_records: 3,
          readable_audio_files: 3,
          total_issues: 0,
          removed_count: 1,
          replaced_count: 0,
          export_filename: 'cleaned_audio_v1_speech_corpus.zip',
        },
        comparison: {
          overall_before: 71.5,
          overall_after: 96.2,
          overall_delta: 24.7,
          issues_before: 3,
          issues_resolved: 3,
        },
      },
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByTestId('audio-after-dqs-score')).toHaveTextContent('96.2');
    });
    expect(screen.getByTestId('audio-dqs-delta')).toHaveTextContent('+24.7');
    expect(screen.getByRole('button', { name: /Download Cleaned ZIP/i })).toBeInTheDocument();
  });

  it('allows marking a structured metadata conflict issue as False Positive (dismiss_issue)', async () => {
    mockGetResults.mockResolvedValue({
      ...BASE_RESULTS,
      issues: [
        {
          id: 305,
          issue_category: 'tabular_metadata',
          issue_type: 'potential_key_conflict',
          severity: 'low',
          record_id: 'rec_102',
          row_number: 2,
          audio_path: 'clips/spk1_take2.wav',
          explanation: 'Rows share grouping key speaker_id with distinct record_id values.',
          details: { conflicting_columns: ['audio_path'], matching_columns: ['speaker_id'] },
        },
      ],
      suggestions: [
        {
          id: 705,
          issue_id: 305,
          issue_category: 'tabular_metadata',
          issue_type: 'potential_key_conflict',
          severity: 'low',
          record_id: 'rec_102',
          row_number: 2,
          audio_path: 'clips/spk1_take2.wav',
          recommended_action: 'manual_review',
          reasoning: 'Rows share grouping key speaker_id with distinct record_id values.',
          evidence: { rule_applied: 'tabular_metadata:potential_key_conflict' },
          expected_impact: 'Preserves records without automatic deletion.',
          confidence: 0.65,
          requires_manual_review: true,
          status: 'pending',
        },
      ],
      suggestion_counts: { total: 1, pending: 1, approved: 0, rejected: 0, applied: 0 },
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByText('potential_key_conflict')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Mark as False Positive/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(705, {
        decision: 'approved',
        selected_action: 'dismiss_issue',
        edited_value: null,
        confirm_destructive: false,
      });
    });
  });

  it('displays side-by-side Original and Enhanced audio players, before/after signal metrics, method, and clipping warning', async () => {
    mockGetResults.mockResolvedValue({
      ...BASE_RESULTS,
      issues: [
        {
          id: 401,
          issue_category: 'audio_signal',
          issue_type: 'high_background_noise',
          severity: 'medium',
          record_id: 'aud_noisy',
          row_number: 2,
          audio_path: 'clips/noisy_speech.wav',
          explanation: 'Elevated background noise floor (-20.0 dBFS).',
          details: { loudness_lufs: -28.4, noise_floor_db: -20.0, estimated_snr_db: 4.5, clarity_score: 48.0 },
        },
        {
          id: 402,
          issue_category: 'audio_signal',
          issue_type: 'audio_clipping',
          severity: 'high',
          record_id: 'aud_clip',
          row_number: 3,
          audio_path: 'clips/clipped_speech.wav',
          explanation: 'Peak clipping detected.',
          details: { clipping_pct: 4.2, peak_amplitude: 1.0, loudness_lufs: -4.2 },
        },
      ],
      suggestions: [
        {
          id: 801,
          issue_id: 401,
          issue_category: 'audio_signal',
          issue_type: 'high_background_noise',
          severity: 'medium',
          record_id: 'aud_noisy',
          row_number: 2,
          audio_path: 'clips/noisy_speech.wav',
          recommended_action: 'denoise_and_normalize',
          reasoning: 'Apply spectral noise reduction.',
          evidence: {
            processing_result: {
              processing_status: 'applied',
              correction_method: 'Spectral Noise Reduction & Loudness Normalization (-20.0 LUFS)',
              original_audio_url: '/api/audio-datasets/21/records/aud_noisy/audio',
              cleaned_audio_url: '/api/audio-analysis/88/cleaned/records/aud_noisy/audio',
              before_metrics: {
                loudness_lufs: -28.4,
                noise_floor_db: -20.0,
                estimated_snr_db: 4.5,
                clarity_score: 48.0,
              },
              after_metrics: {
                loudness_lufs: -20.1,
                noise_floor_db: -42.5,
                estimated_snr_db: 22.4,
                clarity_score: 86.0,
              },
            },
          },
          expected_impact: 'Reduces noise floor and normalizes to -20 LUFS.',
          confidence: 0.88,
          requires_manual_review: false,
          status: 'applied',
        },
        {
          id: 802,
          issue_id: 402,
          issue_category: 'audio_signal',
          issue_type: 'audio_clipping',
          severity: 'high',
          record_id: 'aud_clip',
          row_number: 3,
          audio_path: 'clips/clipped_speech.wav',
          recommended_action: 'manual_review',
          reasoning: 'Lost clipped waveform data cannot reliably be recovered.',
          evidence: { rule_applied: 'audio_signal:audio_clipping' },
          expected_impact: 'Flagged for manual review.',
          confidence: 0.72,
          requires_manual_review: true,
          status: 'pending',
        },
      ],
      suggestion_counts: { total: 2, pending: 1, approved: 0, rejected: 0, applied: 1 },
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByText(/Enhancement Method: Spectral Noise Reduction/i)).toBeInTheDocument();
    });

    expect(screen.getByLabelText('Enhanced Audio')).toBeInTheDocument();
    expect(screen.getAllByLabelText('Original Audio').length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Loudness:\s*-28\.4 LUFS\s*→\s*-20\.1 LUFS/i)).toBeInTheDocument();
    expect(screen.getByText(/Noise Floor:\s*-20\.0 dBFS\s*→\s*-42\.5 dBFS/i)).toBeInTheDocument();
    expect(screen.getByText(/Signal Clarity:\s*48\.0\/100\s*→\s*86\.0\/100/i)).toBeInTheDocument();
    expect(screen.getByText(/cannot be reliably recovered/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Attenuate Headroom/i })).toBeInTheDocument();
  });
});
