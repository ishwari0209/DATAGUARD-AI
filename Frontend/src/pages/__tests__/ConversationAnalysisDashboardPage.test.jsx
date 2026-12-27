import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import ConversationAnalysisDashboardPage from '../ConversationAnalysisDashboardPage';

const mockGetStatus = vi.fn();
const mockGetResults = vi.fn();
const mockGetHistory = vi.fn();
const mockDecide = vi.fn();
const mockApply = vi.fn();
const mockUndo = vi.fn();
const mockDownload = vi.fn();
const mockRetry = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({ success: vi.fn(), error: vi.fn(), info: vi.fn() }),
}));

vi.mock('../../services/conversationDatasetService', () => ({
  getConversationAnalysisStatus: (...args) => mockGetStatus(...args),
  getConversationAnalysisResults: (...args) => mockGetResults(...args),
  getConversationCorrectionHistory: (...args) => mockGetHistory(...args),
  decideConversationSuggestion: (...args) => mockDecide(...args),
  applyConversationCorrections: (...args) => mockApply(...args),
  undoConversationCorrections: (...args) => mockUndo(...args),
  bulkDecideConversationSuggestions: vi.fn(),
  downloadCleanedConversationDataset: (...args) => mockDownload(...args),
  retryConversationAnalysis: (...args) => mockRetry(...args),
}));

const BASE_RESULTS = {
  run: {
    id: 91,
    conversation_dataset_id: 14,
    message_column: 'message',
    status: 'completed',
    current_stage: 'completed',
    total_records: 10,
    total_conversations: 3,
    total_issues: 2,
  },
  dataset: {
    id: 14,
    filename: 'support_dialogues.csv',
    file_type: 'csv',
    file_size: 4096,
    total_records: 10,
    total_conversations: 3,
  },
  overview: {
    total_records: 10,
    total_conversations: 3,
    total_issues: 2,
    affected_conversations: 2,
    conversation_structure_count: 1,
    conversation_consistency_count: 1,
    missing_text_count: 0,
    duplicate_text_count: 0,
    text_noise_count: 0,
    spelling_grammar_count: 0,
    severity_counts: { high: 1, medium: 1, low: 0 },
    conversation_stats: { avg_turns_per_conversation: 3.33 },
  },
  issues: [
    {
      id: 401,
      agent_name: 'Conversation Structure Agent',
      issue_category: 'conversation_structure',
      issue_type: 'duplicate_turn_number',
      severity: 'high',
      conversation_id: 'conv_1',
      row_number: 3,
      original_value: '2',
      explanation: 'Duplicate turn number 2 in conv_1.',
      evidence: { rule: 'unique_turn_per_conversation' },
    },
  ],
  suggestions: [
    {
      id: 801,
      issue_id: 401,
      agent_name: 'Conversation Structure Agent',
      issue_category: 'conversation_structure',
      issue_type: 'duplicate_turn_number',
      severity: 'high',
      conversation_id: 'conv_1',
      row_number: 3,
      original_value: '2',
      suggested_value: '4',
      recommended_action: 'renumber_turn',
      reasoning: 'Duplicate turn number 2 in conv_1.',
      evidence: {},
      confidence: 0.94,
      requires_manual_review: false,
      status: 'pending',
    },
  ],
  suggestion_counts: { total: 1, pending: 1, approved: 0, rejected: 0, applied: 0 },
  cleaned_exports: [],
  total_pages: 1,
  quality_evaluation: {
    before: {
      overall_score: 82.5,
      completeness_score: 100.0,
      uniqueness_score: 75.0,
      validity_score: 80.0,
      consistency_score: 75.0,
      formula: 'DQS = 0.30 * Completeness + 0.25 * Uniqueness + 0.25 * Validity + 0.20 * Consistency',
    },
    after: null,
    comparison: null,
  },
};

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/conversation-analysis/91']}>
      <Routes>
        <Route path="/conversation-analysis/:runId" element={<ConversationAnalysisDashboardPage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('ConversationAnalysisDashboardPage', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mockGetStatus.mockResolvedValue(BASE_RESULTS.run);
    mockGetResults.mockResolvedValue(BASE_RESULTS);
    mockGetHistory.mockResolvedValue({ history_batches: [], decision_logs: [] });
    mockDecide.mockResolvedValue({ message: 'Approved.', suggestion: { id: 801, status: 'approved' } });
  });

  it('displays conversation stats, before DQS, and inline approve decision', async () => {
    renderPage();

    await waitFor(() => {
      expect(screen.getByTestId('conv-before-dqs-score')).toHaveTextContent('82.5');
      expect(screen.getByText('duplicate_turn_number')).toBeInTheDocument();
    });
    expect(screen.queryByRole('button', { name: /Keep Both/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Keep One/i })).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /Delete Copies/i })).not.toBeInTheDocument();
    expect(screen.getByTestId('conv-after-dqs-pending')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /^Approve$/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(801, {
        decision: 'approved',
        selected_action: null,
        edited_value: null,
        retained_record_id: null,
        retained_row_number: null,
        confirm_destructive: false,
      });
    });
  });

  it('renders Text Pipeline agent-card loading UI with real parallel/sequential statuses and transitions to dashboard', async () => {
    let pollCount = 0;
    mockGetStatus.mockImplementation(async () => {
      pollCount += 1;
      if (pollCount === 1) {
        return {
          id: 91,
          status: 'processing',
          current_stage: 'running_text_agents',
          total_records: 10,
          started_at: new Date().toISOString(),
          agent_states: {
            'Missing Text Agent': { status: 'completed', issues_found: 0 },
            'Duplicate Text Agent': { status: 'running', issues_found: 0 },
            'Text Noise Agent': { status: 'running', issues_found: 0 },
            'Spelling & Grammar Agent': { status: 'pending', issues_found: 0 },
            'Conversation Structure Agent': { status: 'pending', issues_found: 0 },
            'Conversation Consistency Agent': { status: 'pending', issues_found: 0 },
          },
        };
      }
      return BASE_RESULTS.run;
    });

    renderPage();

    await waitFor(() => {
      expect(
        screen.getByRole('heading', { name: /Running Conversational Quality Detection Pipeline/i })
      ).toBeInTheDocument();
    });
    expect(screen.getByTestId('conv-current-stage-label')).toHaveTextContent('running_text_agents');

    expect(screen.getByTestId('conv-agent-card-missing_text_agent')).toHaveAttribute('data-status', 'completed');
    expect(screen.getByTestId('conv-agent-card-duplicate_text_agent')).toHaveAttribute('data-status', 'running');
    expect(screen.getByTestId('conv-agent-card-text_noise_agent')).toHaveAttribute('data-status', 'running');
    expect(screen.getByTestId('conv-agent-card-spelling_grammar_agent')).toHaveAttribute('data-status', 'pending');
    expect(screen.getByTestId('conv-agent-card-conversation_structure_agent')).toHaveAttribute('data-status', 'pending');
    expect(screen.getByTestId('conv-agent-card-conversation_consistency_agent')).toHaveAttribute('data-status', 'pending');

    expect(screen.getByText('Completed')).toBeInTheDocument();
    expect(screen.getAllByText('Running')).toHaveLength(2);
    expect(screen.getAllByText('Pending')).toHaveLength(3);
    expect(screen.getByLabelText('Completed')).toBeInTheDocument();
    expect(screen.getAllByLabelText('Running')).toHaveLength(2);
    expect(screen.getAllByLabelText('Pending')).toHaveLength(3);

    // Poll transitions to completed dashboard automatically
    await waitFor(
      () => {
        expect(screen.getByTestId('conv-before-dqs-score')).toHaveTextContent('82.5');
      },
      { timeout: 5000 }
    );
  });

  it('displays Failed agent card status, error banner, and triggers retry when Retry Analysis is clicked', async () => {
    mockGetStatus.mockResolvedValue({
      id: 91,
      status: 'failed',
      current_stage: 'checking_structure',
      error_message: 'Structure validator timed out.',
      agent_states: {
        'Missing Text Agent': { status: 'completed', issues_found: 0 },
        'Duplicate Text Agent': { status: 'completed', issues_found: 0 },
        'Text Noise Agent': { status: 'completed', issues_found: 0 },
        'Spelling & Grammar Agent': { status: 'completed', issues_found: 0 },
        'Conversation Structure Agent': {
          status: 'failed',
          issues_found: 0,
          error: 'Structure validator timed out.',
        },
        'Conversation Consistency Agent': { status: 'pending', issues_found: 0 },
      },
    });
    mockRetry.mockResolvedValue({ id: 92, status: 'pending' });

    renderPage();

    await waitFor(() => {
      expect(screen.getByTestId('conv-progress-error-banner')).toBeInTheDocument();
    });
    expect(
      screen.getByRole('heading', { name: /Running Conversational Quality Detection Pipeline/i })
    ).toBeInTheDocument();
    expect(screen.getByTestId('conv-agent-card-conversation_structure_agent')).toHaveAttribute('data-status', 'failed');
    expect(screen.getByLabelText('Failed')).toBeInTheDocument();
    expect(screen.getByText('Failed')).toBeInTheDocument();
    expect(screen.getByText(/Structure validator timed out/i)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: /Retry Analysis/i }));
    await waitFor(() => {
      expect(mockRetry).toHaveBeenCalledWith('91');
    });
  });

  it('supports Keep Both, Keep One selection, Delete Copies confirmation, Undo, and History for exact duplicates', async () => {
    const dupResults = {
      ...BASE_RESULTS,
      overview: {
        ...BASE_RESULTS.overview,
        duplicate_text_count: 1,
      },
      issues: [
        {
          id: 501,
          agent_name: 'Duplicate Text Agent',
          issue_category: 'duplicate_text',
          issue_type: 'exact_duplicate',
          severity: 'high',
          conversation_id: 'conv_2',
          row_number: 4,
          record_id: 'row_4',
          matched_record_id: 'row_2',
          original_value: 'Where is my package?',
          explanation: 'Exact duplicate message across rows 2 and 4.',
          evidence: {
            occurrences: [
              { record_id: 'row_2', row_number: 2, conversation_id: 'conv_2', turn_number: 1, speaker_role: 'user', message: 'Where is my package?', is_first: true },
              { record_id: 'row_4', row_number: 4, conversation_id: 'conv_2', turn_number: 3, speaker_role: 'user', message: 'Where is my package?', is_first: false },
            ],
          },
        },
      ],
      suggestions: [
        {
          id: 901,
          issue_id: 501,
          agent_name: 'Duplicate Text Agent',
          issue_category: 'duplicate_text',
          issue_type: 'exact_duplicate',
          severity: 'high',
          conversation_id: 'conv_2',
          row_number: 4,
          original_value: 'Where is my package?',
          suggested_value: '[keep_original_delete_copy]',
          recommended_action: 'keep_original_delete_copy',
          reasoning: 'Duplicate detected across rows 2 and 4.',
          evidence: {
            occurrences: [
              { record_id: 'row_2', row_number: 2, conversation_id: 'conv_2', turn_number: 1, speaker_role: 'user', message: 'Where is my package?', is_first: true },
              { record_id: 'row_4', row_number: 4, conversation_id: 'conv_2', turn_number: 3, speaker_role: 'user', message: 'Where is my package?', is_first: false },
            ],
          },
          confidence: 0.99,
          requires_manual_review: true,
          status: 'pending',
        },
      ],
      cleaned_exports: [{ id: 22, filename: 'cleaned_conv_v1.csv' }],
    };

    mockGetResults.mockResolvedValue(dupResults);
    mockGetHistory.mockResolvedValue({
      history_batches: [{ id: 1, batch_name: 'Apply #1', applied_count: 1 }],
      decision_logs: [
        {
          id: 11,
          suggestion_id: 901,
          decision: 'approved',
          before_value: 'Where is my package?',
          after_value: '[keep_one: row_4]',
        },
      ],
    });
    mockDecide.mockResolvedValue({ message: 'Saved.', suggestion: { id: 901, status: 'approved' } });
    mockUndo.mockResolvedValue({ message: 'Reverted.', reverted_count: 1 });

    renderPage();

    await waitFor(() => {
      expect(screen.getByText('exact_duplicate')).toBeInTheDocument();
    });

    // Duplicate occurrences visible on card
    expect(screen.getByText(/Duplicate Occurrences \(2\)/i)).toBeInTheDocument();

    // 1. Keep Both
    fireEvent.click(screen.getByRole('button', { name: /Keep Both/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(901, {
        decision: 'approved',
        selected_action: 'keep_both',
        edited_value: null,
        retained_record_id: null,
        retained_row_number: null,
        confirm_destructive: false,
      });
    });

    // 2. Keep One -> pick second occurrence (Row 4)
    fireEvent.click(screen.getByRole('button', { name: /Keep One/i }));
    expect(screen.getByTestId('keep-one-modal')).toBeInTheDocument();
    const radios = screen.getAllByRole('radio');
    expect(radios).toHaveLength(2);
    fireEvent.click(radios[1]);
    fireEvent.click(screen.getByRole('button', { name: /Confirm Keep Row 4/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(901, {
        decision: 'approved',
        selected_action: 'keep_one',
        edited_value: null,
        retained_record_id: 'row_4',
        retained_row_number: 4,
        confirm_destructive: true,
      });
    });

    // 3. Delete Copies -> confirmation dialog showing original and copies
    fireEvent.click(screen.getByRole('button', { name: /^Delete Copies$/i }));
    expect(screen.getByText(/Confirm Delete Duplicate Copies/i)).toBeInTheDocument();
    const confirmDeleteButtons = screen.getAllByRole('button', { name: /^Delete Copies$/i });
    fireEvent.click(confirmDeleteButtons[confirmDeleteButtons.length - 1]);
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(901, {
        decision: 'approved',
        selected_action: 'delete_copies',
        edited_value: null,
        retained_record_id: null,
        retained_row_number: null,
        confirm_destructive: true,
      });
    });

    // 4. Undo and History
    fireEvent.click(screen.getByRole('button', { name: /History/i }));
    expect(screen.getByText(/\[keep_one: row_4\]/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Undo Last Export/i }));
    await waitFor(() => {
      expect(mockUndo).toHaveBeenCalledWith('91', { export_id: 22, target_status: 'pending' });
    });
  });

  it('displays After DQS improvement and download button when cleaned export exists', async () => {
    mockGetResults.mockResolvedValue({
      ...BASE_RESULTS,
      cleaned_exports: [{ id: 15, filename: 'cleaned_conv_v1_support_dialogues.csv' }],
      quality_evaluation: {
        ...BASE_RESULTS.quality_evaluation,
        after: {
          overall_score: 97.5,
          completeness_score: 100.0,
          uniqueness_score: 100.0,
          validity_score: 95.0,
          consistency_score: 95.0,
        },
        comparison: {
          overall_before: 82.5,
          overall_after: 97.5,
          overall_delta: 15.0,
        },
      },
    });

    renderPage();

    await waitFor(() => {
      expect(screen.getByTestId('conv-after-dqs-score')).toHaveTextContent('97.5');
    });
    expect(screen.getByTestId('conv-dqs-delta')).toHaveTextContent('+15');
    expect(screen.getByRole('button', { name: /Download Cleaned Dataset/i })).toBeInTheDocument();
  });
});
