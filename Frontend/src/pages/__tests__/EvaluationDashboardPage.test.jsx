import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import EvaluationDashboardPage from '../EvaluationDashboardPage';

const mockUploadBenchmark = vi.fn();
const mockListBenchmarks = vi.fn();
const mockListCompletedRuns = vi.fn();
const mockListHistory = vi.fn();
const mockRunEvaluation = vi.fn();
const mockGetStatus = vi.fn();
const mockGetRun = vi.fn();
const mockDownloadReport = vi.fn();
const mockListUnifiedDatasets = vi.fn();
const mockGetDatasetColumns = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
  SkeletonBlock: ({ className }) => <div data-testid="skeleton" className={className} />,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));

vi.mock('recharts', () => ({
  ResponsiveContainer: ({ children }) => <div data-testid="recharts-container">{children}</div>,
  BarChart: ({ children }) => <div>{children}</div>,
  Bar: () => <div />,
  CartesianGrid: () => <div />,
  XAxis: () => <div />,
  YAxis: () => <div />,
  Tooltip: () => <div />,
  Legend: () => <div />,
  Cell: () => <div />,
}));

vi.mock('../../services/evaluationService', () => ({
  uploadBenchmark: (...args) => mockUploadBenchmark(...args),
  listBenchmarks: (...args) => mockListBenchmarks(...args),
  listCompletedRuns: (...args) => mockListCompletedRuns(...args),
  listEvaluationHistory: (...args) => mockListHistory(...args),
  runEvaluation: (...args) => mockRunEvaluation(...args),
  getEvaluationStatus: (...args) => mockGetStatus(...args),
  getEvaluationRun: (...args) => mockGetRun(...args),
  downloadEvaluationReport: (...args) => mockDownloadReport(...args),
}));

vi.mock('../../services/datasetService', () => ({
  listUnifiedDatasets: (...args) => mockListUnifiedDatasets(...args),
  listDatasets: vi.fn().mockResolvedValue({ datasets: [] }),
  getDatasetColumns: (...args) => mockGetDatasetColumns(...args),
}));

const SAMPLE_BENCHMARKS = [
  {
    id: 1,
    name: 'Multimodal Bench',
    dataset_type: 'multimodal',
    detected_modalities: ['image', 'text'],
    corrupted_dataset_id: null,
    total_rows: 12,
    total_columns: 4,
    has_ground_truth: true,
    annotation_source: 'explicit_verified',
    annotation_summary: { total: 4 },
  },
  {
    id: 2,
    name: 'Tabular Churn Bench',
    dataset_type: 'tabular',
    detected_modalities: ['tabular'],
    corrupted_dataset_id: 9,
    total_rows: 40,
    total_columns: 5,
    has_ground_truth: true,
    annotation_source: 'auto_derived',
    annotation_summary: { total: 6 },
  },
];

const UNIFIED_DATASETS = [
  { uid: 'audio:10', id: 10, dataset_type: 'audio', filename: 'speech.zip', record_count: 8, column_count: 3 },
  { uid: 'conversational:11', id: 11, dataset_type: 'conversational', filename: 'chats.csv', record_count: 20, column_count: 5 },
  { uid: 'image:12', id: 12, dataset_type: 'image', filename: 'pets.zip', record_count: 6, column_count: 2 },
  { uid: 'text:13', id: 13, dataset_type: 'text', filename: 'reviews.csv', record_count: 15, column_count: 3 },
  { uid: 'tabular:9', id: 9, dataset_type: 'tabular', filename: 'churn.csv', record_count: 40, column_count: 5 },
  { uid: 'multimodal:14', id: 14, dataset_type: 'multimodal', filename: 'catalog.zip', record_count: 10, column_count: 4 },
];

const MULTIMODAL_RUN = {
  id: 55,
  dataset_name: 'Multimodal Bench',
  dataset_type: 'multimodal',
  detected_modalities: ['image', 'text'],
  pipeline_name: 'Multimodal Quality Detection Pipeline',
  pipeline_agents: ['Missing Image Agent', 'Duplicate Text Agent'],
  dataset_rows: 12,
  dataset_columns: 4,
  has_ground_truth: true,
  annotation_source: 'explicit_verified',
  status: 'completed',
  created_at: '2026-12-27T06:00:00Z',
  agent_states: {
    'Missing Image Agent': { status: 'completed', issues_found: 2, duration_ms: 14.5 },
    'Duplicate Text Agent': { status: 'failed', issues_found: 0, error: 'Timeout' },
  },
  detection_metrics: {
    available: true,
    partial_ground_truth: true,
    inapplicable_issue_types: ['audio_clipping'],
    overall: { tp: 3, fp: 1, fn: 0, ground_truth_count: 3, predicted_count: 4, precision: 0.75, recall: 1.0, f1_score: 0.857 },
    agents: {
      missing_image_agent: { agent_key: 'missing_image_agent', label: 'Missing Image Agent', evaluated: true, tp: 2, fp: 0, fn: 0, precision: 1.0, recall: 1.0, f1_score: 1.0 },
    },
    by_modality: {
      image: { tp: 2, fp: 0, fn: 0, precision: 1.0, recall: 1.0, f1_score: 1.0 },
      text: { tp: 1, fp: 1, fn: 0, precision: 0.5, recall: 1.0, f1_score: 0.667 },
    },
  },
  correction_metrics: {
    available: true,
    correction_accuracy: 66.67,
    suggested_accuracy: 66.67,
    approval_rate_pct: 100.0,
    total_ground_truth_errors: 3,
    total_suggested_corrections: 3,
    total_applied_corrections: 3,
    total_evaluated_corrections: 3,
    correct_corrections: 2,
    incorrect_corrections_count: 1,
    unresolved_errors_count: 1,
    by_agent: {},
    by_correction_type: {},
    incorrect_corrections: [{ asset_path: 'img/bad.png', corrected_value: 'keep', expected_value: 'removed' }],
    unresolved_errors: [],
  },
  preservation_metrics: {
    available: true,
    preservation_rate: 95.0,
    total_original_valid_rows: 10,
    preserved_valid_rows: 9,
    total_original_valid_cells: 20,
    preserved_valid_cells: 19,
    modified_valid_cells_count: 0,
    unintended_deleted_rows_count: 1,
  },
  efficiency_metrics: {
    available: true,
    total_processing_time_ms: 42.5,
    parallel_wall_time_ms: 42.5,
    cumulative_agent_time_ms: 68.0,
    peak_memory_mb: 1.25,
    heap_memory_mb: 1.25,
    process_memory_mb: 98.4,
    dataset_size_bytes: 20480,
    items_processed: 12,
    dataset_rows: 12,
    dataset_columns: 4,
    errors_detected: 4,
    corrections_suggested: 3,
    corrections_applied: 3,
    failed_agents: ['Duplicate Text Agent'],
    execution_errors: [{ agent: 'Duplicate Text Agent', error: 'Timeout' }],
    agent_timings: [{ stage: 'Missing Image Agent', label: 'Missing Image Agent', duration_ms: 14.5, share_pct: 100 }],
    size_comparison: [],
  },
  model_performance_metrics: {
    available: true,
    task_type: 'classification',
    target_column: 'churn',
    model_name: 'LogisticRegression',
    train_samples: 30,
    test_samples: 10,
    class_labels: ['No', 'Yes'],
    before_confusion_matrix: [[4, 1], [2, 3]],
    after_confusion_matrix: [[5, 0], [1, 4]],
    comparison: {
      accuracy: { before: 0.7, after: 0.9, delta: 0.2, improved: true, pct_change: 28.57 },
    },
    summary: 'Accuracy improved from 0.70 to 0.90.',
  },
  modality_metrics: {
    issue_counts_by_modality: { image: 2, text: 2 },
    detection_by_modality: {
      image: { tp: 2, fp: 0, fn: 0, precision: 1.0, recall: 1.0, f1_score: 1.0 },
      text: { tp: 1, fp: 1, fn: 0, precision: 0.5, recall: 1.0, f1_score: 0.667 },
    },
  },
  limitations: [],
};

describe('EvaluationDashboardPage Phase D + E UI', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockListBenchmarks.mockResolvedValue(SAMPLE_BENCHMARKS);
    mockListCompletedRuns.mockResolvedValue([
      {
        uid: 'tabular:29',
        analysis_run_id: 29,
        dataset_id: 9,
        dataset_type: 'tabular',
        dataset_name: 'employee_corrupted.csv',
        total_rows: 11,
        total_columns: 6,
        total_issues: 5,
        has_execution_metrics: true,
        created_at: '2026-12-27T05:00:00Z',
        cleaned_exports: [
          {
            id: 41,
            filename: 'employee_cleaned_v2.csv',
            file_type: 'csv',
            total_rows: 10,
            applied_corrections_count: 5,
            created_at: '2026-12-27T05:05:00Z',
          },
        ],
      },
    ]);
    mockListUnifiedDatasets.mockResolvedValue({ datasets: UNIFIED_DATASETS });
    mockListHistory.mockResolvedValue([MULTIMODAL_RUN]);
    mockGetDatasetColumns.mockResolvedValue({ columns: [{ name: 'churn', semantic_type: 'categorical' }] });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('supports unified 6-modality selection, pipeline preview, and all results tabs including confusion matrices & multimodal breakdown', async () => {
    render(
      <MemoryRouter>
        <EvaluationDashboardPage />
      </MemoryRouter>
    );

    // Wait for initial load
    await waitFor(() => expect(screen.getByTestId('selected-pipeline-preview')).toBeInTheDocument());
    expect(screen.getByText(/Detected Type: multimodal/i)).toBeInTheDocument();

    // Switch to Unified Dataset selector -> verify Audio, Conversational, Text, Image, Tabular, Multimodal exist
    fireEvent.click(screen.getByRole('button', { name: /Uploaded Dataset \(6\)/i }));
    const unifiedSelect = screen.getByLabelText('Select Unified Dataset');
    expect(unifiedSelect).toBeInTheDocument();
    expect(screen.getByText(/\[AUDIO\] speech\.zip/i)).toBeInTheDocument();
    expect(screen.getByText(/\[CONVERSATIONAL\] chats\.csv/i)).toBeInTheDocument();

    // Audio dataset disables ML Target Column
    expect(screen.getByTestId('selected-pipeline-preview')).toHaveTextContent('Audio Quality Detection Pipeline');
    expect(screen.getByText('N/A for audio')).toBeInTheDocument();

    // Verify Detection tab modality-wise breakdown & partial GT notice
    expect(screen.getByText(/Modality-Wise Detection Breakdown/i)).toBeInTheDocument();
    expect(screen.getByText(/Excluded inapplicable GT issue types/i)).toBeInTheDocument();

    // Switch to Correction Evaluation tab -> verify Clean Ref Accuracy & separate User Approval Rate
    fireEvent.click(screen.getByRole('button', { name: 'Correction Evaluation' }));
    expect(screen.getByText('Correction Accuracy (Clean Ref)')).toBeInTheDocument();
    expect(screen.getAllByText('66.67%').length).toBeGreaterThanOrEqual(2);
    expect(screen.getByText('User Approval Rate')).toBeInTheDocument();
    expect(screen.getByText('100.00%')).toBeInTheDocument();

    // Switch to Processing Efficiency tab -> verify Wall-Clock, Heap, Process RSS, Size, Failed Agents
    fireEvent.click(screen.getByRole('button', { name: 'Processing Efficiency' }));
    expect(screen.getByText('Wall-Clock Time')).toBeInTheDocument();
    expect(screen.getByText('Python Heap Peak')).toBeInTheDocument();
    expect(screen.getByText('Process Memory (RSS)')).toBeInTheDocument();
    expect(screen.getByText('98.4 MB')).toBeInTheDocument();
    expect(screen.getByText('20.0 KB')).toBeInTheDocument();
    expect(screen.getByText(/Agent Execution Errors \(Duplicate Text Agent\)/i)).toBeInTheDocument();

    // Switch to ML Model Comparison -> verify Before & After Confusion Matrices
    fireEvent.click(screen.getByRole('button', { name: 'ML Model Comparison' }));
    expect(screen.getByText('Before Cleaning Confusion Matrix')).toBeInTheDocument();
    expect(screen.getByText('After Cleaning Confusion Matrix')).toBeInTheDocument();

    // Switch to Multimodal Results tab
    fireEvent.click(screen.getByRole('button', { name: 'Multimodal Results' }));
    expect(screen.getByText(/Per-Modality Ground-Truth Scores/i)).toBeInTheDocument();
    expect(screen.getByText(/Executed Modality Agents/i)).toBeInTheDocument();

    // Report download buttons
    fireEvent.click(screen.getByRole('button', { name: /Download Report \(\.md\)/i }));
    await waitFor(() => expect(mockDownloadReport).toHaveBeenCalledWith(55, 'markdown'));
  });

  it('tracks real 8-stage progress & agent statuses via polling and handles failed runs with retry', async () => {
    mockListHistory.mockResolvedValue([]);

    mockRunEvaluation.mockResolvedValueOnce({
      id: 77,
      status: 'processing',
      dataset_name: 'Multimodal Bench',
      dataset_type: 'multimodal',
      detected_modalities: ['image', 'text'],
      pipeline_name: 'Multimodal Quality Detection Pipeline',
      pipeline_agents: ['Missing Image Agent', 'Duplicate Text Agent'],
      current_stage: 'agent_execution',
      progress_state: {
        current_stage_key: 'agent_execution',
        current_stage_label: 'Agent Execution',
        progress_percentage: 37.5,
        elapsed_ms: 120.5,
        stages: [
          { key: 'benchmark_validation', label: 'Benchmark Validation', status: 'completed' },
          { key: 'dataset_classification', label: 'Dataset Classification', status: 'completed' },
          { key: 'pipeline_selection', label: 'Pipeline Selection', status: 'completed' },
          { key: 'agent_execution', label: 'Agent Execution', status: 'running' },
          { key: 'issue_consolidation', label: 'Issue Consolidation', status: 'pending' },
          { key: 'ground_truth_comparison', label: 'Ground-Truth Comparison', status: 'pending' },
          { key: 'metric_calculation', label: 'Metric Calculation', status: 'pending' },
          { key: 'report_generation', label: 'Report Generation', status: 'pending' },
        ],
      },
      agent_states: {
        'Missing Image Agent': { status: 'completed', issues_found: 1, duration_ms: 12 },
        'Duplicate Text Agent': { status: 'running', issues_found: 0 },
      },
    });

    // First poll returns failure to test real error handling & Retry
    mockGetStatus.mockResolvedValueOnce({
      id: 77,
      status: 'failed',
      dataset_type: 'multimodal',
      pipeline_name: 'Multimodal Quality Detection Pipeline',
      pipeline_agents: ['Missing Image Agent', 'Duplicate Text Agent'],
      current_stage: 'failed',
      error_message: 'Synthetic agent failure',
      progress_state: {
        current_stage_label: 'Failed',
        progress_percentage: 37.5,
        stages: [
          { key: 'benchmark_validation', label: 'Benchmark Validation', status: 'completed' },
          { key: 'dataset_classification', label: 'Dataset Classification', status: 'completed' },
          { key: 'pipeline_selection', label: 'Pipeline Selection', status: 'completed' },
          { key: 'agent_execution', label: 'Agent Execution', status: 'failed' },
          { key: 'issue_consolidation', label: 'Issue Consolidation', status: 'pending' },
          { key: 'ground_truth_comparison', label: 'Ground-Truth Comparison', status: 'pending' },
          { key: 'metric_calculation', label: 'Metric Calculation', status: 'pending' },
          { key: 'report_generation', label: 'Report Generation', status: 'pending' },
        ],
      },
      agent_states: {
        'Missing Image Agent': { status: 'completed', issues_found: 1 },
        'Duplicate Text Agent': { status: 'failed', error: 'Crash' },
      },
    });

    render(
      <MemoryRouter>
        <EvaluationDashboardPage />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByRole('button', { name: 'Run Evaluation' })).toBeInTheDocument());
    fireEvent.click(screen.getByRole('button', { name: 'Run Evaluation' }));

    await waitFor(() => expect(screen.getByTestId('evaluation-progress-tracker')).toBeInTheDocument());
    expect(screen.getByTestId('eval-progress-pct')).toHaveTextContent('37.5%');
    expect(screen.getByTestId('eval-stage-agent_execution')).toHaveAttribute('data-status', 'running');
    expect(screen.getByTestId('eval-agent-missing_image_agent')).toHaveAttribute('data-status', 'completed');
    expect(screen.getByTestId('eval-agent-duplicate_text_agent')).toHaveAttribute('data-status', 'running');

    // Wait for real status poll (~600ms) -> failed banner appears
    await waitFor(() => expect(screen.getByTestId('eval-progress-error-banner')).toBeInTheDocument(), {
      timeout: 3000,
    });
    expect(within(screen.getByTestId('eval-progress-error-banner')).getByText('Synthetic agent failure')).toBeInTheDocument();

    // Retry succeeds synchronously and transitions automatically to Results Dashboard
    mockRunEvaluation.mockResolvedValueOnce({
      ...MULTIMODAL_RUN,
      model_performance_metrics: {
        available: false,
        reason: "Downstream tabular ML evaluation is not applicable automatically for 'multimodal' datasets.",
      },
    });
    fireEvent.click(screen.getByRole('button', { name: /Retry Evaluation/i }));
    await waitFor(() => expect(screen.getByText('Evaluation #55')).toBeInTheDocument());

    // Verify clear unavailable ML explanation when ML is not applicable
    fireEvent.click(screen.getByRole('button', { name: 'ML Model Comparison' }));
    expect(screen.getByText('Downstream ML Comparison Not Available')).toBeInTheDocument();
    expect(screen.getByText(/not applicable automatically for 'multimodal' datasets/i)).toBeInTheDocument();
  });

  it('supports Phase 3 Completed Pipeline Run selection, Cleaned Export & Ref Benchmark, and unavailable telemetry display', async () => {
    mockListHistory.mockResolvedValue([]);
    mockRunEvaluation.mockResolvedValueOnce({
      ...MULTIMODAL_RUN,
      id: 99,
      dataset_type: 'tabular',
      detected_modalities: ['tabular'],
      pipeline_name: 'Tabular Quality Detection Pipeline',
      evaluation_mode: 'completed_run',
      source_analysis_run_id: 29,
      source_cleaned_export_id: 41,
      analysis_run_id: 29,
      cleaned_export_id: 41,
      efficiency_metrics: {
        available: false,
        reason: 'Persisted execution timing and resource telemetry were unavailable for this historical run.',
        total_processing_time_ms: 0,
        heap_memory_mb: null,
        process_memory_mb: null,
        errors_detected: 5,
        failed_agents: [],
        agent_timings: [],
        size_comparison: [],
      },
    });

    render(
      <MemoryRouter>
        <EvaluationDashboardPage />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByRole('button', { name: /Completed Pipeline Run \(1\)/i })).toBeInTheDocument());
    fireEvent.click(screen.getByRole('button', { name: /Completed Pipeline Run \(1\)/i }));

    expect(screen.getByLabelText('Select Completed Analysis Run')).toBeInTheDocument();
    expect(screen.getByLabelText('Select Cleaned Export')).toBeInTheDocument();
    const refBenchSelect = screen.getByLabelText('Select Clean Reference Benchmark');
    fireEvent.change(refBenchSelect, { target: { value: '2' } });

    fireEvent.click(screen.getByRole('button', { name: 'Run Evaluation' }));

    await waitFor(() =>
      expect(mockRunEvaluation).toHaveBeenCalledWith(
        expect.objectContaining({
          analysis_run_id: 29,
          cleaned_export_id: 41,
          benchmark_id: 2,
          dataset_id: 9,
          source_dataset_type: 'tabular',
          auto_apply_mode: 'none',
        })
      )
    );

    await waitFor(() => expect(screen.getByText(/Pipeline Run #29 · Export #41/i)).toBeInTheDocument());

    fireEvent.click(screen.getByRole('button', { name: 'Processing Efficiency' }));
    expect(screen.getByText('Persisted Execution Telemetry Unavailable')).toBeInTheDocument();
  });

  it('supports optional AI-Cleaned Output upload, displays all three artifact names, and marks unavailable correction accuracy clearly', async () => {
    mockListHistory.mockResolvedValue([]);
    mockUploadBenchmark.mockResolvedValueOnce({
      message: 'Evaluation benchmark uploaded successfully.',
      annotations_count: 4,
      benchmark: {
        id: 10,
        name: 'Titanic 3-Artifact Bench',
        dataset_type: 'tabular',
        corrupted_filename: 'titanic_corrupted.csv',
        clean_filename: 'titanic_clean.csv',
        cleaned_filename: 'titanic_ai_cleaned.csv',
        has_cleaned_output: true,
        total_rows: 100,
        total_columns: 12,
        has_ground_truth: true,
        annotation_source: 'auto_derived',
        annotation_summary: { total: 4 },
      },
    });
    mockListBenchmarks
      .mockResolvedValueOnce([])
      .mockResolvedValueOnce([
        {
          id: 10,
          name: 'Titanic 3-Artifact Bench',
          dataset_type: 'tabular',
          corrupted_filename: 'titanic_corrupted.csv',
          clean_filename: 'titanic_clean.csv',
          cleaned_filename: 'titanic_ai_cleaned.csv',
          has_cleaned_output: true,
          total_rows: 100,
          total_columns: 12,
          has_ground_truth: true,
          annotation_source: 'auto_derived',
          annotation_summary: { total: 4 },
        },
      ]);
    mockRunEvaluation
      .mockResolvedValueOnce({
        ...MULTIMODAL_RUN,
        id: 101,
        dataset_name: 'Titanic 3-Artifact Bench',
        dataset_type: 'tabular',
        detected_modalities: ['tabular'],
        pipeline_name: 'Tabular Quality Detection Pipeline',
        artifacts: {
          corrupted_input_filename: 'titanic_corrupted.csv',
          clean_reference_filename: 'titanic_clean.csv',
          cleaned_output_filename: 'titanic_ai_cleaned.csv',
          cleaned_output_source: 'benchmark_upload',
        },
        detection_metrics: {
          ...MULTIMODAL_RUN.detection_metrics,
          pre_existing_missing: {
            available: true,
            total: 866,
            raw_missing_detected_total: 866,
            by_column: { Cabin: 687, Age: 177, Embarked: 2 },
          },
          pre_existing_outliers: {
            available: true,
            total: 90,
            raw_anomalies_detected_total: 100,
            by_column: { Fare: 63, SibSp: 26, Parch: 1 },
          },
          agents: {
            missing_value: {
              agent_key: 'missing_value',
              label: 'Missing Value Detection',
              tp: 0,
              fp: 0,
              fn: 0,
              evaluated: false,
              precision: null,
              recall: null,
              f1_score: null,
              raw_predicted_count: 866,
              pre_existing_missing_count: 866,
            },
            anomaly: {
              agent_key: 'anomaly',
              label: 'Anomaly Detection',
              tp: 7,
              fp: 0,
              fn: 0,
              evaluated: true,
              precision: 1.0,
              recall: 1.0,
              f1_score: 1.0,
              raw_predicted_count: 100,
              pre_existing_outlier_count: 90,
            },
          },
        },
        correction_metrics: {
          ...MULTIMODAL_RUN.correction_metrics,
          available: true,
          correction_accuracy: 100.0,
          correct_corrections: 4,
          total_evaluated_corrections: 4,
        },
      })
      .mockResolvedValueOnce({
        ...MULTIMODAL_RUN,
        id: 102,
        dataset_name: 'No Cleaned Output Bench',
        dataset_type: 'tabular',
        detected_modalities: ['tabular'],
        artifacts: {
          corrupted_input_filename: 'corr_only.csv',
          clean_reference_filename: 'clean_ref.csv',
          cleaned_output_filename: null,
          cleaned_output_source: 'none',
        },
        correction_metrics: {
          ...MULTIMODAL_RUN.correction_metrics,
          available: true,
          reason: 'No evaluated corrections have been applied yet; supply an AI-Cleaned Output or apply corrections.',
          correction_accuracy: null,
          correct_corrections: 0,
          total_evaluated_corrections: 0,
        },
      });

    render(
      <MemoryRouter>
        <EvaluationDashboardPage />
      </MemoryRouter>
    );

    await waitFor(() => expect(screen.getByLabelText('AI-Cleaned Output Dataset')).toBeInTheDocument());

    const corruptedInput = screen.getByLabelText(/Corrupted Dataset \*/i);
    const cleanInput = screen.getByLabelText('Clean Reference Dataset');
    const cleanedInput = screen.getByLabelText(/AI-Cleaned Output Dataset/i);

    const fCorr = new File(['a,b\n1,\n'], 'titanic_corrupted.csv', { type: 'text/csv' });
    const fClean = new File(['a,b\n1,2\n'], 'titanic_clean.csv', { type: 'text/csv' });
    const fCleaned = new File(['a,b\n1,2\n'], 'titanic_ai_cleaned.csv', { type: 'text/csv' });

    fireEvent.change(corruptedInput, { target: { files: [fCorr] } });
    fireEvent.change(cleanInput, { target: { files: [fClean] } });
    fireEvent.change(cleanedInput, { target: { files: [fCleaned] } });

    fireEvent.click(screen.getByRole('button', { name: 'Upload Benchmark' }));

    await waitFor(() =>
      expect(mockUploadBenchmark).toHaveBeenCalledWith(
        expect.objectContaining({
          corruptedFile: fCorr,
          cleanFile: fClean,
          cleanedFile: fCleaned,
        })
      )
    );

    await waitFor(() =>
      expect(screen.getByText(/Uploaded AI-Cleaned Output \(No Rerun\)/i)).toBeInTheDocument()
    );

    fireEvent.click(screen.getByRole('button', { name: 'Run Evaluation' }));
    await waitFor(() => expect(screen.getByText('Evaluation #101')).toBeInTheDocument());

    // All three artifact names must be displayed
    expect(screen.getByText('titanic_corrupted.csv')).toBeInTheDocument();
    expect(screen.getByText('titanic_clean.csv')).toBeInTheDocument();
    expect(screen.getByText('titanic_ai_cleaned.csv')).toBeInTheDocument();

    // Pre-existing missing & clean outlier summaries rendered separately
    expect(screen.getByText('Pre-Existing Missing Values (Excluded from Detection False Positives)')).toBeInTheDocument();
    expect(screen.getByText('Cabin: 687')).toBeInTheDocument();
    expect(screen.getByText('Age: 177')).toBeInTheDocument();
    expect(screen.getByText('Embarked: 2')).toBeInTheDocument();
    expect(screen.getByText('Legitimate Statistical Outliers (Excluded from Anomaly False Positives)')).toBeInTheDocument();
    expect(screen.getByText('Fare: 63')).toBeInTheDocument();
    expect(screen.getByText('SibSp: 26')).toBeInTheDocument();
    expect(screen.getByText('Parch: 1')).toBeInTheDocument();

    // Backward-compatible run without AI-Cleaned Output marks Correction Accuracy as Unavailable
    fireEvent.click(screen.getByRole('button', { name: 'Run Evaluation' }));
    await waitFor(() => expect(screen.getByText('Evaluation #102')).toBeInTheDocument());
    expect(screen.getByText('corr_only.csv')).toBeInTheDocument();
    expect(screen.getByText('clean_ref.csv')).toBeInTheDocument();
    expect(screen.getByText('Not provided')).toBeInTheDocument();
    expect(screen.getAllByText('Unavailable').length).toBeGreaterThanOrEqual(1);
  });
});
