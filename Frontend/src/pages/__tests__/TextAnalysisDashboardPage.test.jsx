import { describe, expect, it, vi, beforeEach } from 'vitest';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';
import TextAnalysisDashboardPage from '../TextAnalysisDashboardPage';

const mockDecide = vi.fn();
const mockBulkDecide = vi.fn();
const mockApply = vi.fn();
const mockUndo = vi.fn();
const mockGetStatus = vi.fn();
const mockGetResults = vi.fn();
const mockGetHistory = vi.fn();
const mockGetIssueDetail = vi.fn();
const mockDownloadCleaned = vi.fn();

vi.mock('../../components/layout/DashboardLayout', () => ({
  default: ({ children }) => <div data-testid="dashboard-layout">{children}</div>,
}));

vi.mock('../../components/common/MotionPrimitives', () => ({
  PageTransition: ({ children, className }) => <div className={className}>{children}</div>,
}));

vi.mock('../../context/ToastContext', () => ({
  useToast: () => ({
    success: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
  }),
}));

vi.mock('../../services/textDatasetService', () => ({
  getTextAnalysisStatus: (...args) => mockGetStatus(...args),
  getTextAnalysisResults: (...args) => mockGetResults(...args),
  getTextCorrectionHistory: (...args) => mockGetHistory(...args),
  getTextIssueDetail: (...args) => mockGetIssueDetail(...args),
  decideTextSuggestion: (...args) => mockDecide(...args),
  bulkDecideTextSuggestions: (...args) => mockBulkDecide(...args),
  applyTextCorrections: (...args) => mockApply(...args),
  undoTextCorrections: (...args) => mockUndo(...args),
  downloadCleanedTextDataset: (...args) => mockDownloadCleaned(...args),
}));

const MISSING_ISSUES = [
  {
    id: 101,
    agent_name: 'Missing Text Agent',
    issue_category: 'missing_text',
    issue_type: 'empty_string',
    severity: 'high',
    record_id: 'r2',
    row_number: 2,
    field_name: 'text',
    original_text: '',
    explanation: 'Empty string value.',
    details: {},
  },
  {
    id: 102,
    agent_name: 'Missing Text Agent',
    issue_category: 'missing_text',
    issue_type: 'whitespace_only',
    severity: 'medium',
    record_id: 'r3',
    row_number: 3,
    field_name: 'text',
    original_text: '   \t ',
    explanation: 'Whitespace only.',
    details: { char_count: 5 },
  },
  {
    id: 103,
    agent_name: 'Missing Text Agent',
    issue_category: 'missing_text',
    issue_type: 'null_value',
    severity: 'high',
    record_id: 'r4',
    row_number: 4,
    field_name: 'text',
    original_text: null,
    explanation: 'NULL text field.',
    details: {},
  },
];

const DUPLICATE_ISSUES = [
  {
    id: 201,
    agent_name: 'Duplicate Text Agent',
    issue_category: 'duplicate_text',
    issue_type: 'exact_duplicate',
    severity: 'high',
    record_id: 'd2',
    row_number: 2,
    field_name: 'text',
    original_text: 'Exact duplicate copy.',
    matched_record_id: 'd1',
    matched_text: 'Exact duplicate copy.',
    similarity_score: 1.0,
    explanation: 'Exact duplicate of d1.',
    details: { duplicate_method: 'exact', anchor_row_number: 1 },
  },
  {
    id: 202,
    agent_name: 'Duplicate Text Agent',
    issue_category: 'duplicate_text',
    issue_type: 'normalized_duplicate',
    severity: 'medium',
    record_id: 'd3',
    row_number: 3,
    field_name: 'text',
    original_text: '  exact duplicate copy. ',
    matched_record_id: 'd1',
    matched_text: 'Exact duplicate copy.',
    similarity_score: 1.0,
    explanation: 'Normalized duplicate of d1.',
    details: { duplicate_method: 'normalized', anchor_row_number: 1, requires_manual_review: true },
  },
  {
    id: 203,
    agent_name: 'Duplicate Text Agent',
    issue_category: 'duplicate_text',
    issue_type: 'semantic_duplicate',
    severity: 'medium',
    record_id: 'd6',
    row_number: 6,
    field_name: 'text',
    original_text: 'Battery lasts all week.',
    matched_record_id: 'd1',
    matched_text: 'Long battery endurance.',
    similarity_score: 0.91,
    explanation: 'Semantic similarity.',
    details: {
      duplicate_method: 'semantic',
      anchor_row_number: 1,
      requires_manual_review: true,
      safe_default_action: 'keep_both',
    },
  },
];

const INITIAL_SUGGESTIONS = [
  {
    id: 1001,
    issue_id: 101,
    agent_name: 'Text Correction Agent',
    issue_category: 'missing_text',
    issue_type: 'empty_string',
    severity: 'high',
    record_id: 'r2',
    row_number: 2,
    field_name: 'text',
    original_text: '',
    suggested_text: null,
    edited_text: null,
    recommended_action: 'delete_row',
    reasoning: 'Empty text -> Delete Entire Row',
    evidence: { reference_values: {} },
    confidence: 0.9,
    requires_manual_review: true,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
  {
    id: 1002,
    issue_id: 102,
    agent_name: 'Text Correction Agent',
    issue_category: 'missing_text',
    issue_type: 'whitespace_only',
    severity: 'medium',
    record_id: 'r3',
    row_number: 3,
    field_name: 'text',
    original_text: '   \t ',
    suggested_text: null,
    edited_text: null,
    recommended_action: 'delete_row',
    reasoning: 'Whitespace only -> Delete Entire Row',
    evidence: { reference_values: {} },
    confidence: 0.88,
    requires_manual_review: true,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
  {
    id: 1003,
    issue_id: 103,
    agent_name: 'Text Correction Agent',
    issue_category: 'missing_text',
    issue_type: 'null_value',
    severity: 'high',
    record_id: 'r4',
    row_number: 4,
    field_name: 'text',
    original_text: null,
    suggested_text: null,
    edited_text: null,
    recommended_action: 'fill_missing_text',
    reasoning: 'Null field -> Fill Missing Text or Delete Row',
    evidence: { reference_values: {} },
    confidence: 0.65,
    requires_manual_review: true,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
  {
    id: 2001,
    issue_id: 201,
    agent_name: 'Text Correction Agent',
    issue_category: 'duplicate_text',
    issue_type: 'exact_duplicate',
    severity: 'high',
    record_id: 'd2',
    row_number: 2,
    field_name: 'text',
    original_text: 'Exact duplicate copy.',
    matched_record_id: 'd1',
    matched_text: 'Exact duplicate copy.',
    suggested_text: null,
    edited_text: null,
    recommended_action: 'keep_original_delete_copy',
    reasoning: 'Default: Keep Original & Delete Copy',
    evidence: { reference_values: { anchor_row_number: 1 } },
    confidence: 0.96,
    requires_manual_review: false,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
  {
    id: 2002,
    issue_id: 202,
    agent_name: 'Text Correction Agent',
    issue_category: 'duplicate_text',
    issue_type: 'normalized_duplicate',
    severity: 'medium',
    record_id: 'd3',
    row_number: 3,
    field_name: 'text',
    original_text: '  exact duplicate copy. ',
    matched_record_id: 'd1',
    matched_text: 'Exact duplicate copy.',
    suggested_text: null,
    edited_text: null,
    recommended_action: 'manual_review_duplicate',
    reasoning: 'Normalized duplicate requires manual review.',
    evidence: { reference_values: { anchor_row_number: 1 } },
    confidence: 0.78,
    requires_manual_review: true,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
  {
    id: 2003,
    issue_id: 203,
    agent_name: 'Text Correction Agent',
    issue_category: 'duplicate_text',
    issue_type: 'semantic_duplicate',
    severity: 'medium',
    record_id: 'd6',
    row_number: 6,
    field_name: 'text',
    original_text: 'Battery lasts all week.',
    matched_record_id: 'd1',
    matched_text: 'Long battery endurance.',
    suggested_text: null,
    edited_text: null,
    recommended_action: 'manual_review_semantic_duplicate',
    reasoning: 'Semantic duplicate requires manual review; Safe default Keep Both.',
    evidence: { reference_values: { anchor_row_number: 1, safe_default_action: 'keep_both' } },
    confidence: 0.84,
    requires_manual_review: true,
    status: 'pending',
    applied_at: null,
    created_at: '2026-12-23T00:00:00Z',
  },
];

let liveSuggestions = [];
let liveExports = [];
let liveQualityEval = null;

const BEFORE_EVAL_FIXTURE = {
  overall_score: 72.5,
  completeness_score: 70.0,
  uniqueness_score: 80.0,
  validity_score: 65.0,
  consistency_score: 75.0,
  total_records: 10,
  total_issues: 6,
  is_empty: false,
  stage: 'before_correction',
  dataset_version: 'original',
  formula_notes: 'DQS = 0.30 × Completeness + 0.25 × Uniqueness + 0.25 × Validity + 0.20 × Consistency.',
  metric_definitions: {
    completeness: { definition: 'Non-empty text records percentage.' },
    uniqueness: { definition: 'Unique records percentage.' },
    validity: { definition: 'Valid text records percentage.' },
    consistency: { definition: 'Formatted records percentage.' },
  },
};

const AFTER_EVAL_FIXTURE = {
  overall_score: 94.5,
  completeness_score: 95.0,
  uniqueness_score: 95.0,
  validity_score: 92.0,
  consistency_score: 96.0,
  total_records: 9,
  total_issues: 1,
  is_empty: false,
  stage: 'after_correction',
  dataset_version: 'v1',
  export_filename: 'cleaned_v1_reviews.csv',
};

function renderPage() {
  return render(
    <MemoryRouter initialEntries={['/text-analysis/77']}>
      <Routes>
        <Route path="/text-analysis/:runId" element={<TextAnalysisDashboardPage />} />
      </Routes>
    </MemoryRouter>
  );
}

describe('TextAnalysisDashboardPage inline Missing Text & Duplicate Text actions', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    liveSuggestions = INITIAL_SUGGESTIONS.map((s) => ({ ...s, evidence: { ...s.evidence } }));
    liveExports = [];
    liveQualityEval = {
      before: { ...BEFORE_EVAL_FIXTURE },
      after: null,
      comparison: null,
    };

    mockGetStatus.mockResolvedValue({
      id: 77,
      status: 'completed',
      current_stage: 'completed',
      text_column: 'text',
      label_column: null,
      agent_states: {},
    });
    mockGetHistory.mockResolvedValue({
      run_id: 77,
      history_batches: [],
      decision_logs: [],
      cleaned_exports: [],
    });
    mockGetResults.mockImplementation(async (_runId, params = {}) => {
      const cat = params.category || 'missing_text';
      const issues = cat === 'duplicate_text' ? DUPLICATE_ISSUES : MISSING_ISSUES;
      const counts = { pending: 0, approved: 0, rejected: 0, applied: 0 };
      for (const s of liveSuggestions) counts[s.status] = (counts[s.status] || 0) + 1;
      return {
        run: {
          id: 77,
          status: 'completed',
          current_stage: 'completed',
          text_column: 'text',
          label_column: null,
        },
        dataset: { id: 12, filename: 'reviews.csv', total_records: 10 },
        overview: {
          total_records: 10,
          total_issues: 6,
          missing_text_count: 3,
          exact_duplicate_count: 1,
          normalized_duplicate_count: 1,
          semantic_duplicate_count: 1,
          noise_issues_count: 0,
          spelling_grammar_count: 0,
          structure_label_count: 0,
        },
        issues,
        total_filtered_issues: issues.length,
        page: 1,
        page_size: 15,
        total_pages: 1,
        suggestions: liveSuggestions.map((s) => ({ ...s })),
        suggestion_counts: counts,
        cleaned_exports: [...liveExports],
        quality_evaluation: liveQualityEval ? { ...liveQualityEval } : null,
      };
    });
    mockDecide.mockImplementation(async (suggestionId, body) => {
      const target = liveSuggestions.find((s) => s.id === suggestionId);
      if (target) {
        target.status = body.decision;
        if (body.selected_action) target.recommended_action = body.selected_action;
        if (body.edited_text !== undefined && body.edited_text !== null) {
          target.edited_text = body.edited_text;
        }
      }
      return { message: 'Saved', suggestion: target };
    });
    mockApply.mockImplementation(async () => {
      for (const s of liveSuggestions) {
        if (s.status === 'approved') s.status = 'applied';
      }
      const exp = {
        id: 501,
        filename: 'cleaned_v1_reviews.csv',
        file_type: 'csv',
        total_records: 8,
        applied_count: 2,
        is_active: true,
      };
      liveExports = [exp];
      liveQualityEval = {
        before: { ...BEFORE_EVAL_FIXTURE },
        after: { ...AFTER_EVAL_FIXTURE },
        comparison: {
          overall_before: 72.5,
          overall_after: 94.5,
          overall_delta: 22.0,
          outcome: 'improved',
          issues_resolved: 5,
        },
      };
      return {
        message: 'Applied corrections.',
        applied_count: 2,
        cleaned_export: exp,
        quality_evaluation: liveQualityEval,
      };
    });
    mockUndo.mockImplementation(async () => {
      for (const s of liveSuggestions) {
        if (s.status === 'applied') s.status = 'pending';
      }
      liveExports = [];
      liveQualityEval = {
        before: { ...BEFORE_EVAL_FIXTURE },
        after: null,
        comparison: null,
      };
      return {
        message: 'Reverted corrections.',
        reverted_count: 2,
        quality_evaluation: liveQualityEval,
      };
    });
  });

  it('never renders a separate Correction Review tab and handles Missing Text inline actions + confirmations', async () => {
    renderPage();

    await waitFor(() => {
      expect(screen.getByText(/Text Quality Detection & Inline Correction/i)).toBeInTheDocument();
    });

    // No separate Correction Review tab!
    expect(screen.queryByRole('button', { name: /Correction Review/i })).not.toBeInTheDocument();

    // Before Correction Evaluation renders real score and "Not evaluated yet." before Apply
    expect(screen.getByTestId('text-quality-evaluation-section')).toBeInTheDocument();
    expect(screen.getByTestId('before-dqs-score')).toHaveTextContent('72.5');
    expect(screen.getByTestId('after-dqs-not-evaluated')).toHaveTextContent(
      /After Correction: Not evaluated yet\./i
    );

    // Empty string & whitespace cards show Delete Entire Row + Edit + Delete Row + Reject + View Details
    const emptyCard = document.querySelector('[data-issue-id="101"]');
    expect(emptyCard).toHaveTextContent(/Suggested Action: Delete Entire Row/i);
    expect(within(emptyCard).getByRole('button', { name: /^Edit$/i })).toBeInTheDocument();
    expect(within(emptyCard).getByRole('button', { name: /^Delete Row$/i })).toBeInTheDocument();
    expect(within(emptyCard).getByRole('button', { name: /View Details/i })).toBeInTheDocument();

    // Clicking Delete Row opens confirmation modal before sending destructive request
    fireEvent.click(within(emptyCard).getByRole('button', { name: /^Delete Row$/i }));
    expect(screen.getByText(/Confirm Delete Entire Row/i)).toBeInTheDocument();
    expect(mockDecide).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('button', { name: /Confirm Delete Row/i }));

    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        1001,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'delete_row',
          confirm_destructive: true,
        })
      );
    });

    // Null card shows Fill Missing Text, Delete Row, Reject; Fill Missing Text uses inline editor
    const nullCard = document.querySelector('[data-issue-id="103"]');
    expect(within(nullCard).getByRole('button', { name: /Fill Missing Text/i })).toBeInTheDocument();
    expect(within(nullCard).getByRole('button', { name: /Delete Row/i })).toBeInTheDocument();
    expect(within(nullCard).getByRole('button', { name: /Reject/i })).toBeInTheDocument();

    fireEvent.click(within(nullCard).getByRole('button', { name: /Fill Missing Text/i }));
    const input = within(nullCard).getByPlaceholderText(/Enter valid non-empty replacement text/i);
    fireEvent.change(input, { target: { value: 'Customer rated 5 stars' } });
    fireEvent.click(within(nullCard).getByRole('button', { name: /Save Fill & Approve/i }));

    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        1003,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'fill_missing_text',
          edited_text: 'Customer rated 5 stars',
        })
      );
    });

    // Apply Approved Corrections prompts confirmation because a Delete Row action is staged
    fireEvent.click(screen.getByRole('button', { name: /Apply Approved Corrections/i }));
    expect(screen.getByText(/Confirm Applying Corrections & Row Deletions/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Apply 2 Correction/i }));

    await waitFor(() => {
      expect(mockApply).toHaveBeenCalledWith('77');
    });
    expect(screen.getByRole('button', { name: /Download Cleaned \(CSV\)/i })).toBeInTheDocument();

    // Evaluation section updates with After Score and Quality Improvement immediately after Apply
    await waitFor(() => {
      expect(screen.getByTestId('after-dqs-score')).toHaveTextContent('94.5');
      expect(screen.getByTestId('dqs-delta')).toHaveTextContent('+22.0');
    });

    // After applying, Undo Correction appears directly inside the applied card and calls undoTextCorrections
    const appliedEmptyCard = document.querySelector('[data-issue-id="101"]');
    fireEvent.click(within(appliedEmptyCard).getByRole('button', { name: /Undo Correction/i }));
    await waitFor(() => {
      expect(mockUndo).toHaveBeenCalledWith('77', {
        suggestion_ids: [1001],
        target_status: 'pending',
      });
    });

    // After Undo, Evaluation returns to "After Correction: Not evaluated yet." while preserving Before score
    await waitFor(() => {
      expect(screen.getByTestId('before-dqs-score')).toHaveTextContent('72.5');
      expect(screen.getByTestId('after-dqs-not-evaluated')).toHaveTextContent(
        /After Correction: Not evaluated yet\./i
      );
    });

    // View Details opens the detail modal cleanly
    mockGetIssueDetail.mockResolvedValueOnce(MISSING_ISSUES[0]);
    fireEvent.click(within(appliedEmptyCard).getByRole('button', { name: /View Details/i }));
    await waitFor(() => {
      expect(screen.getByText(/Issue & Correction Details/i)).toBeInTheDocument();
      expect(screen.getByText(/Linked Suggestion #1001/i)).toBeInTheDocument();
    });
  });

  it('renders Duplicate Text 3 options per card, manual review guards, Delete Both confirmation, and Undo', async () => {
    renderPage();

    await waitFor(() => {
      expect(screen.getByRole('button', { name: /Duplicate Text/i })).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: /Duplicate Text/i }));

    await waitFor(() => {
      expect(document.querySelector('[data-issue-id="201"]')).toBeInTheDocument();
    });

    // Semantic & Normalized duplicates require manual review and semantic highlights Keep Both (Safe Default)
    const exactCard = document.querySelector('[data-issue-id="201"]');
    const normCard = document.querySelector('[data-issue-id="202"]');
    const semCard = document.querySelector('[data-issue-id="203"]');

    expect(normCard).toHaveTextContent(/Manual Review Required/i);
    expect(semCard).toHaveTextContent(/Manual Review Required/i);
    expect(within(semCard).getByRole('button', { name: /Keep Both \(Safe Default\)/i })).toBeInTheDocument();

    // Only the 1 exact duplicate is bulk-approvable, never normalized/semantic
    expect(screen.getByRole('button', { name: /Bulk Approve Safe \(1\)/i })).toBeInTheDocument();

    // Option A: Keep Original & Delete Copy
    fireEvent.click(within(exactCard).getByRole('button', { name: /Keep Original & Delete Copy/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        2001,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'keep_original_delete_copy',
        })
      );
      expect(screen.getByRole('button', { name: /Apply Approved Corrections \(1\)/i })).toBeInTheDocument();
    });

    // Option B: Keep Both on Semantic
    const freshSemCard = document.querySelector('[data-issue-id="203"]');
    fireEvent.click(within(freshSemCard).getByRole('button', { name: /Keep Both/i }));
    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        2003,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'keep_both',
        })
      );
    });

    // Option C: Delete Both requires explicit confirmation modal showing BOTH matched records
    const freshNormCard = document.querySelector('[data-issue-id="202"]');
    fireEvent.click(within(freshNormCard).getByRole('button', { name: /Delete Both/i }));
    expect(screen.getByText(/Confirm Delete Both Duplicate Records/i)).toBeInTheDocument();
    expect(screen.getByText(/Record d1 \(Row 1\) AND Record d3 \(Row 3\)/i)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: /Confirm Delete Both/i }));

    await waitFor(() => {
      expect(mockDecide).toHaveBeenCalledWith(
        2002,
        expect.objectContaining({
          decision: 'approved',
          selected_action: 'delete_both',
          confirm_destructive: true,
        })
      );
    });
  });
});
