import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  Check,
  CheckCheck,
  ChevronLeft,
  ChevronRight,
  CopyCheck,
  Download,
  Edit3,
  Eye,
  History,
  Layers,
  Loader2,
  MessageSquare,
  Play,
  RotateCcw,
  Search,
  ShieldAlert,
  SkipForward,
  Trash2,
  X,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import ConfirmModal from '../components/common/ConfirmModal';
import ConversationProgressTracker from '../components/analysis/ConversationProgressTracker';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  applyConversationCorrections,
  bulkDecideConversationSuggestions,
  decideConversationSuggestion,
  downloadCleanedConversationDataset,
  getConversationAnalysisResults,
  getConversationAnalysisStatus,
  getConversationCorrectionHistory,
  retryConversationAnalysis,
  undoConversationCorrections,
} from '../services/conversationDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';

const TABS = [
  { id: 'all', label: 'All Issues', overviewKey: 'total_issues' },
  { id: 'conversation_structure', label: 'Structure & Turns', overviewKey: 'conversation_structure_count' },
  { id: 'conversation_consistency', label: 'Consistency & Roles', overviewKey: 'conversation_consistency_count' },
  { id: 'missing_text', label: 'Empty Messages', overviewKey: 'missing_text_count' },
  { id: 'duplicate_text', label: 'Duplicate Turns', overviewKey: 'duplicate_text_count' },
  { id: 'text_noise', label: 'Message Noise', overviewKey: 'text_noise_count' },
  { id: 'spelling_grammar', label: 'Spelling & Grammar', overviewKey: 'spelling_grammar_count' },
];

const SEVERITY_BADGE = {
  high: 'bg-rose-50 border-rose-200 text-rose-700',
  medium: 'bg-amber-50 border-amber-200 text-amber-800',
  low: 'bg-sky-50 border-sky-200 text-sky-700',
};

const STATUS_BADGE = {
  pending: 'bg-amber-50 text-amber-800 border-amber-200',
  approved: 'bg-sky-50 text-sky-800 border-sky-200',
  rejected: 'bg-rose-50 text-rose-800 border-rose-200',
  applied: 'bg-emerald-50 text-emerald-800 border-emerald-200',
};

export default function ConversationAnalysisDashboardPage() {
  const { runId } = useParams();
  const navigate = useNavigate();
  const toast = useToast();

  const [runStatus, setRunStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [retrying, setRetrying] = useState(false);
  const [loadingIssues, setLoadingIssues] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [busySuggestionId, setBusySuggestionId] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [error, setError] = useState('');

  const [activeTab, setActiveTab] = useState('all');
  const [severityFilter, setSeverityFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);

  const [editingSuggestionId, setEditingSuggestionId] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [keepOneState, setKeepOneState] = useState(null);
  const [confirmModal, setConfirmModal] = useState(null);
  const [detailModal, setDetailModal] = useState(null);

  const fetchResults = useCallback(
    async (targetPage = page, { silent = false } = {}) => {
      try {
        if (!silent) setLoadingIssues(true);
        const params = { page: targetPage, page_size: 15 };
        if (activeTab !== 'all') params.category = activeTab;
        if (severityFilter) params.severity = severityFilter;
        if (statusFilter) params.correction_status = statusFilter;
        if (searchQuery) params.search = searchQuery;

        const data = await getConversationAnalysisResults(runId, params);
        setResults(data);
        setRunStatus(data.run);
      } catch (err) {
        setError(extractApiError(err, 'Failed to load conversational analysis results.'));
      } finally {
        setLoadingIssues(false);
        setLoading(false);
      }
    },
    [runId, activeTab, severityFilter, statusFilter, searchQuery, page]
  );

  const loadHistory = useCallback(async () => {
    try {
      const h = await getConversationCorrectionHistory(runId);
      setHistoryData(h);
    } catch {
      // ignore non-critical prefetch
    }
  }, [runId]);

  useEffect(() => {
    let active = true;
    let timer = null;
    const startedAtWall = Date.now();
    const POLL_TIMEOUT_MS = 180000;

    setResults(null);
    setError('');
    setLoading(true);

    const poll = async () => {
      try {
        const st = await getConversationAnalysisStatus(runId);
        if (!active) return;
        setRunStatus(st);
        if (st.status === 'pending' || st.status === 'processing') {
          setLoading(false);
          if (Date.now() - startedAtWall > POLL_TIMEOUT_MS) {
            setError('Analysis timed out while waiting for completion. You can retry safely.');
            return;
          }
          timer = setTimeout(poll, 900);
        } else if (st.status === 'completed') {
          await loadHistory();
        } else if (st.status === 'failed') {
          setError(st.error_message || 'Conversational analysis failed.');
          setLoading(false);
        }
      } catch (err) {
        if (active) {
          setError(extractApiError(err, 'Failed to check conversational analysis status.'));
          setLoading(false);
        }
      }
    };

    poll();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [runId]);

  const handleRetryAnalysis = async () => {
    if (retrying) return;
    try {
      setRetrying(true);
      setError('');
      const newRun = await retryConversationAnalysis(runId);
      toast.info('Re-running conversational quality analysis.', 'Analysis Retried');
      navigate(`/conversation-analysis/${newRun.id}`, { replace: true });
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to retry conversational analysis.'));
    } finally {
      setRetrying(false);
    }
  };

  useEffect(() => {
    if (runStatus?.status === 'completed') {
      fetchResults(page);
    }
  }, [activeTab, severityFilter, statusFilter, searchQuery, page, runStatus?.status, fetchResults]);

  const suggestionByIssueId = useMemo(() => {
    const map = new Map();
    (results?.suggestions || []).forEach((s) => {
      if (s.issue_id) map.set(s.issue_id, s);
    });
    return map;
  }, [results?.suggestions]);

  const safeBulkPendingIds = useMemo(() => {
    return (results?.suggestions || [])
      .filter(
        (s) =>
          s.status === 'pending' &&
          !s.requires_manual_review &&
          Number(s.confidence || 0) >= 0.85 &&
          s.recommended_action !== 'remove_row'
      )
      .map((s) => s.id);
  }, [results?.suggestions]);

  const handleDecide = async (
    suggestionId,
    decision,
    {
      selectedAction = null,
      editedValue = null,
      retainedRecordId = null,
      retainedRowNumber = null,
      confirmDestructive = false,
    } = {}
  ) => {
    if (busySuggestionId === suggestionId) return;
    try {
      setBusySuggestionId(suggestionId);
      const res = await decideConversationSuggestion(suggestionId, {
        decision,
        selected_action: selectedAction,
        edited_value: editedValue,
        retained_record_id: retainedRecordId,
        retained_row_number: retainedRowNumber,
        confirm_destructive: confirmDestructive,
      });
      toast.success(res.message || `Suggestion ${decision}.`, 'Decision Saved');
      setEditingSuggestionId(null);
      setEditDraft('');
      setKeepOneState(null);
      setConfirmModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to save decision.'));
    } finally {
      setBusySuggestionId(null);
    }
  };

  const handleBulkApproveSafe = async () => {
    if (!safeBulkPendingIds.length) return;
    try {
      const res = await bulkDecideConversationSuggestions(runId, {
        suggestion_ids: safeBulkPendingIds,
        decision: 'approved',
      });
      toast.success(res.message, 'Bulk Approval Saved');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Bulk approval failed.'));
    }
  };

  const handleApply = async () => {
    const approvedCount = results?.suggestion_counts?.approved ?? 0;
    if (!approvedCount || applying) return;
    try {
      setApplying(true);
      const res = await applyConversationCorrections(runId);
      toast.success(res.message, 'Cleaned Export Created');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to apply approved corrections.'));
    } finally {
      setApplying(false);
    }
  };

  const handleUndo = async (payload = { target_status: 'pending' }) => {
    try {
      setUndoing(true);
      const res = await undoConversationCorrections(runId, payload);
      toast.info(res.message, 'Corrections Reverted');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Undo failed.'));
    } finally {
      setUndoing(false);
    }
  };

  if (loading || !results || runStatus?.status === 'pending' || runStatus?.status === 'processing' || runStatus?.status === 'failed' || error) {
    if (error || !results || runStatus?.status !== 'completed') {
      return (
        <DashboardLayout>
          <PageTransition className="space-y-4">
            <ConversationProgressTracker
              runStatus={runStatus}
              errorMessage={error}
              retrying={retrying}
              onRetry={handleRetryAnalysis}
            />
          </PageTransition>
        </DashboardLayout>
      );
    }
  }

  const ov = results.overview || {};
  const qEval = results.quality_evaluation || {};
  const beforeEval = qEval.before;
  const afterEval = qEval.after;
  const compEval = qEval.comparison;
  const suggestionCounts = results.suggestion_counts || {
    total: 0,
    pending: 0,
    approved: 0,
    rejected: 0,
    applied: 0,
  };
  const issues = results.issues || [];
  const activeExport = results.cleaned_exports?.[0] || null;
  const sevCounts = ov.severity_counts || { high: 0, medium: 0, low: 0 };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        {/* Header Bar */}
        <div className="flex flex-col gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:flex-row lg:items-center lg:justify-between">
          <div>
            <Link
              to={`/conversation-datasets/${results.dataset.id}`}
              className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:text-sky-900"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Dataset Preview
            </Link>
            <div className="mt-2 flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-600">
                <MessageSquare className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-xl font-bold text-[#101828]">
                  Conversational Quality Dashboard — {results.dataset.filename}
                </h1>
                <p className="text-xs text-ink-muted">
                  Run #{runId} &bull; {ov.total_conversations || 0} conversation(s) &bull; {ov.total_records || 0} turn(s) &bull; Original file preserved immutably
                </p>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <button
              type="button"
              onClick={() => setHistoryOpen((v) => !v)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3.5 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
            >
              <History className="h-3.5 w-3.5 text-sky-600" />
              History ({historyData?.history_batches?.length || 0})
            </button>

            {activeExport && (
              <>
                <button
                  type="button"
                  disabled={undoing}
                  onClick={() => handleUndo({ export_id: activeExport.id, target_status: 'pending' })}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-amber-200 bg-amber-50 px-3.5 py-2 text-xs font-semibold text-amber-900 hover:bg-amber-100 disabled:opacity-50"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                  Undo Last Export
                </button>
                <button
                  type="button"
                  onClick={() => downloadCleanedConversationDataset(runId, activeExport.id)}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100"
                >
                  <Download className="h-3.5 w-3.5" />
                  Download Cleaned Dataset
                </button>
              </>
            )}

            <button
              type="button"
              disabled={applying || (suggestionCounts.approved ?? 0) === 0}
              onClick={handleApply}
              className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-50"
            >
              {applying ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Play className="h-3.5 w-3.5 text-brand-400" />}
              Apply Corrections ({suggestionCounts.approved ?? 0})
            </button>
          </div>
        </div>

        {/* Summary KPI Strip */}
        <div className="grid grid-cols-2 gap-4 md:grid-cols-6">
          {[
            { label: 'Total Conversations', value: ov.total_conversations ?? 0 },
            { label: 'Total Messages', value: ov.total_records ?? 0 },
            { label: 'Avg Turns / Conv', value: ov.conversation_stats?.avg_turns_per_conversation ?? 0 },
            { label: 'Detected Issues', value: ov.total_issues ?? 0 },
            { label: 'High Severity', value: sevCounts.high ?? 0 },
            { label: 'Affected Conversations', value: ov.affected_conversations ?? 0 },
          ].map((k) => (
            <div key={k.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">{k.label}</p>
              <p className="mt-1 text-2xl font-bold text-[#101828]">{k.value}</p>
            </div>
          ))}
        </div>

        {/* Before & After Conversational DQS Section */}
        {beforeEval && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-sm font-bold text-[#101828]">
                  Before &amp; After Conversational Data Quality Score (DQS)
                </h2>
                <p className="text-xs text-ink-muted">{beforeEval.formula}</p>
              </div>
              <div className="flex items-center gap-3 text-xs">
                <div className="rounded-xl border border-sky-200 bg-[#F5FAFF] px-3.5 py-2 text-center">
                  <span className="block text-[10px] font-semibold uppercase text-ink-subtle">Before</span>
                  <strong data-testid="conv-before-dqs-score" className="text-lg text-[#101828]">
                    {beforeEval.overall_score}
                  </strong>
                </div>
                {afterEval ? (
                  <div className="rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-center">
                    <span className="block text-[10px] font-semibold uppercase text-emerald-700">After</span>
                    <strong data-testid="conv-after-dqs-score" className="text-lg text-emerald-800">
                      {afterEval.overall_score}
                    </strong>
                    {compEval && (
                      <span
                        data-testid="conv-dqs-delta"
                        className="ml-1.5 text-[11px] font-bold text-emerald-700"
                      >
                        ({compEval.overall_delta >= 0 ? `+${compEval.overall_delta}` : compEval.overall_delta})
                      </span>
                    )}
                  </div>
                ) : (
                  <div
                    data-testid="conv-after-dqs-pending"
                    className="rounded-xl border border-dashed border-sky-200 bg-[#F8FCFF] px-3.5 py-2 text-[11px] text-ink-muted"
                  >
                    Approve &amp; Apply corrections to measure After DQS
                  </div>
                )}
              </div>
            </div>

            <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
              {[
                { key: 'completeness_score', label: 'Completeness (30%)' },
                { key: 'uniqueness_score', label: 'Uniqueness (25%)' },
                { key: 'validity_score', label: 'Validity (25%)' },
                { key: 'consistency_score', label: 'Consistency (20%)' },
              ].map((dim) => (
                <div key={dim.key} className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-3 text-xs">
                  <p className="font-semibold text-ink-subtle">{dim.label}</p>
                  <p className="mt-1 font-bold text-[#101828]">
                    {beforeEval[dim.key]}%
                    {afterEval && (
                      <span className="ml-2 text-emerald-700">&rarr; {afterEval[dim.key]}%</span>
                    )}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* History Drawer */}
        {historyOpen && historyData && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3">
            <h2 className="text-sm font-bold text-[#101828]">Correction History &amp; Audit Trail</h2>
            {historyData.decision_logs?.length ? (
              <div className="max-h-56 overflow-y-auto divide-y divide-sky-100 text-xs">
                {historyData.decision_logs.map((log) => (
                  <div key={log.id} className="flex flex-wrap items-center justify-between gap-2 py-2">
                    <div>
                      <span className="rounded bg-[#EAF6FF] px-2 py-0.5 font-mono font-semibold text-sky-800 uppercase">
                        {log.decision}
                      </span>
                      <span className="ml-2 text-[#101828]">
                        Suggestion #{log.suggestion_id}: {log.before_value ?? 'null'} &rarr; {log.after_value ?? 'null'}
                      </span>
                    </div>
                    <span className="text-[11px] text-ink-subtle">{log.decided_at}</span>
                  </div>
                ))}
              </div>
            ) : (
              <p className="text-xs text-ink-muted">No review decisions recorded yet.</p>
            )}
          </div>
        )}

        {/* Category Tabs & Filters */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card space-y-3">
          <div className="flex flex-wrap items-center gap-2">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => {
                  setActiveTab(t.id);
                  setPage(1);
                }}
                className={`rounded-xl px-3 py-1.5 text-xs font-semibold transition ${
                  activeTab === t.id
                    ? 'bg-[#101828] text-white'
                    : 'bg-[#F5FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                }`}
              >
                {t.label} ({ov[t.overviewKey] ?? 0})
              </button>
            ))}
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3 pt-2 border-t border-sky-100">
            <div className="flex flex-wrap items-center gap-2 text-xs">
              <div className="relative">
                <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-sky-500" />
                <input
                  type="text"
                  value={searchInput}
                  onChange={(e) => {
                    setSearchInput(e.target.value);
                    setSearchQuery(e.target.value);
                    setPage(1);
                  }}
                  placeholder="Search conversation, message, rule..."
                  className="h-9 rounded-xl border border-sky-200 bg-[#F5FAFF] pl-8 pr-3 text-xs text-[#101828] focus:border-brand-400 focus:outline-none"
                />
              </div>

              <select
                value={severityFilter}
                onChange={(e) => {
                  setSeverityFilter(e.target.value);
                  setPage(1);
                }}
                className="h-9 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 font-semibold text-[#101828]"
              >
                <option value="">All Severities</option>
                <option value="high">High</option>
                <option value="medium">Medium</option>
                <option value="low">Low</option>
              </select>

              <select
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setPage(1);
                }}
                className="h-9 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 font-semibold text-[#101828]"
              >
                <option value="">All Review Statuses</option>
                <option value="pending">Pending ({suggestionCounts.pending ?? 0})</option>
                <option value="approved">Approved ({suggestionCounts.approved ?? 0})</option>
                <option value="rejected">Rejected ({suggestionCounts.rejected ?? 0})</option>
                <option value="applied">Applied ({suggestionCounts.applied ?? 0})</option>
              </select>
            </div>

            <button
              type="button"
              disabled={safeBulkPendingIds.length === 0}
              onClick={handleBulkApproveSafe}
              className="inline-flex items-center gap-1.5 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-xs font-semibold text-emerald-800 hover:bg-emerald-100 disabled:opacity-40"
            >
              <CheckCheck className="h-3.5 w-3.5" />
              Bulk Approve Safe ({safeBulkPendingIds.length})
            </button>
          </div>
        </div>

        {/* Issue & Correction Review Cards */}
        {loadingIssues ? (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-10 text-center text-xs text-ink-muted shadow-card">
            Loading conversational issues...
          </div>
        ) : issues.length === 0 ? (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-10 text-center text-xs text-ink-muted shadow-card">
            No conversational quality issues match the current filters.
          </div>
        ) : (
          <div className="space-y-3">
            {issues.map((iss) => {
              const sugg = suggestionByIssueId.get(iss.id);
              const isEditing = sugg && editingSuggestionId === sugg.id;
              const isBusy = sugg && busySuggestionId === sugg.id;
              const isApplied = sugg?.status === 'applied';

              const rawOccurrences =
                sugg?.evidence?.occurrences || iss.evidence?.occurrences || [];
              const fallbackOccurrences =
                rawOccurrences.length >= 2
                  ? rawOccurrences
                  : iss.issue_category === 'duplicate_text' && iss.matched_record_id
                  ? [
                      {
                        record_id: iss.matched_record_id,
                        row_number:
                          iss.evidence?.original_row_number ||
                          iss.details?.anchor_row_number ||
                          null,
                        message: iss.matched_value,
                        is_first: true,
                      },
                      {
                        record_id: iss.record_id,
                        row_number: iss.row_number,
                        message: iss.original_value,
                        is_first: false,
                      },
                    ]
                  : [];
              const isCrossRowDup =
                iss.issue_category === 'duplicate_text' &&
                iss.details?.duplicate_method !== 'intra_record_sentence' &&
                fallbackOccurrences.length >= 2;
              const firstOcc = fallbackOccurrences[0];
              const copyOccs = fallbackOccurrences.slice(1);
              const retainedRow = sugg?.evidence?.retained_row_number;
              const removedRows = sugg?.evidence?.removed_row_numbers || [];

              return (
                <div
                  key={iss.id}
                  data-testid={`conv-issue-card-${iss.id}`}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3"
                >
                  <div className="flex flex-col gap-3 md:flex-row md:items-start md:justify-between">
                    <div className="space-y-1.5 min-w-0">
                      <div className="flex flex-wrap items-center gap-2">
                        <span
                          className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                            SEVERITY_BADGE[iss.severity] || SEVERITY_BADGE.medium
                          }`}
                        >
                          {iss.severity}
                        </span>
                        <span className="rounded-md bg-[#F5FAFF] px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
                          {iss.issue_type}
                        </span>
                        <span className="rounded-md bg-slate-100 px-2 py-0.5 text-[11px] font-medium text-slate-700">
                          {iss.agent_name}
                        </span>
                        {iss.conversation_id && (
                          <span className="text-xs font-mono text-[#101828]">
                            Conv: {iss.conversation_id}
                          </span>
                        )}
                        {iss.row_number && (
                          <span className="text-xs font-mono text-ink-subtle">
                            Row {iss.row_number}
                          </span>
                        )}
                        {sugg && (
                          <span
                            className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                              STATUS_BADGE[sugg.status] || STATUS_BADGE.pending
                            }`}
                          >
                            {sugg.status}
                          </span>
                        )}
                      </div>

                      <p className="text-sm font-semibold text-[#101828] break-words">
                        {iss.original_value ?? <span className="italic text-ink-subtle">(missing / null)</span>}
                      </p>
                      <p className="text-xs text-ink-muted">{iss.explanation}</p>

                      {isCrossRowDup && (
                        <div className="mt-2 rounded-xl border border-sky-100 bg-[#F8FCFF] p-3 text-[11px] space-y-1.5">
                          <p className="font-semibold text-[#101828]">
                            Duplicate Occurrences ({fallbackOccurrences.length}):
                          </p>
                          <div className="flex flex-wrap gap-2">
                            {fallbackOccurrences.map((occ) => (
                              <span
                                key={`${occ.record_id}-${occ.row_number}`}
                                className={`inline-flex items-center gap-1 rounded-lg border px-2 py-1 font-mono ${
                                  occ.is_first
                                    ? 'border-indigo-200 bg-indigo-50 text-indigo-800'
                                    : 'border-sky-200 bg-white text-[#101828]'
                                }`}
                              >
                                Row {occ.row_number ?? '?'} ({occ.record_id})
                                {occ.is_first ? ' • Original' : ' • Copy'}
                              </span>
                            ))}
                          </div>
                          {(retainedRow !== undefined || removedRows.length > 0) && (
                            <p className="text-sky-900 font-medium">
                              {retainedRow !== undefined && `Retained: Row ${retainedRow}`}
                              {removedRows.length > 0 && ` • To Remove: Row(s) ${removedRows.join(', ')}`}
                            </p>
                          )}
                        </div>
                      )}

                      {sugg && (
                        <p className="text-[11px] text-ink-subtle">
                          Suggested Action:{' '}
                          <strong className="text-[#101828]">{sugg.recommended_action}</strong>
                          {sugg.suggested_value ? ` (${sugg.suggested_value})` : ''} &bull; Confidence:{' '}
                          <strong className="text-[#101828]">{Math.round((sugg.confidence || 0) * 100)}%</strong>
                        </p>
                      )}
                      {sugg?.edited_value && (
                        <p className="text-xs font-semibold text-sky-700">
                          Edited Value: {sugg.edited_value}
                        </p>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => setDetailModal({ issue: iss, suggestion: sugg })}
                        className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
                      >
                        <Eye className="h-3.5 w-3.5 text-sky-600" />
                        Evidence
                      </button>

                      {sugg && !isApplied && (
                        <>
                          {isCrossRowDup ? (
                            <>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  handleDecide(sugg.id, 'approved', { selectedAction: 'keep_both' })
                                }
                                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 text-xs font-semibold text-sky-900 hover:bg-[#EAF6FF] disabled:opacity-50"
                              >
                                <Layers className="h-3.5 w-3.5" />
                                Keep Both
                              </button>

                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  setKeepOneState({
                                    suggestion: sugg,
                                    issue: iss,
                                    occurrences: fallbackOccurrences,
                                    retainedRowNumber: firstOcc?.row_number,
                                    retainedRecordId: firstOcc?.record_id,
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-xl border border-indigo-200 bg-indigo-50 px-3 py-1.5 text-xs font-semibold text-indigo-800 hover:bg-indigo-100 disabled:opacity-50"
                              >
                                <CopyCheck className="h-3.5 w-3.5" />
                                Keep One
                              </button>

                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => {
                                  const copyRowText = copyOccs
                                    .map((o) => `Row ${o.row_number ?? '?'} (${o.record_id})`)
                                    .join(', ');
                                  setConfirmModal({
                                    title: 'Confirm Delete Duplicate Copies',
                                    description: `Retain original Row ${firstOcc?.row_number ?? '?'} (${firstOcc?.record_id || 'anchor'}) and delete ${copyOccs.length} copy/copies [${copyRowText}] from the cleaned dataset? Original uploaded file remains unchanged.`,
                                    confirmLabel: 'Delete Copies',
                                    onConfirm: () =>
                                      handleDecide(sugg.id, 'approved', {
                                        selectedAction: 'delete_copies',
                                        confirmDestructive: true,
                                      }),
                                  });
                                }}
                                className="inline-flex items-center gap-1 rounded-xl bg-amber-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-amber-700 disabled:opacity-50"
                              >
                                <Trash2 className="h-3.5 w-3.5" />
                                Delete Copies
                              </button>
                            </>
                          ) : (
                            sugg.suggested_value &&
                            sugg.recommended_action !== 'remove_row' && (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDecide(sugg.id, 'approved')}
                                className="inline-flex items-center gap-1 rounded-xl bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-50"
                              >
                                <Check className="h-3.5 w-3.5" />
                                Approve
                              </button>
                            )
                          )}

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => {
                              setEditingSuggestionId(sugg.id);
                              setEditDraft(sugg.edited_value || sugg.suggested_value || iss.original_value || '');
                            }}
                            className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
                          >
                            <Edit3 className="h-3.5 w-3.5 text-sky-600" />
                            Edit
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() =>
                              handleDecide(sugg.id, 'approved', { selectedAction: 'skip_record' })
                            }
                            className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <SkipForward className="h-3.5 w-3.5" />
                            Skip
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleDecide(sugg.id, 'rejected')}
                            className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white px-3 py-1.5 text-xs font-semibold text-slate-700 hover:bg-slate-50"
                          >
                            <X className="h-3.5 w-3.5" />
                            Reject
                          </button>

                          {!isCrossRowDup && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                setConfirmModal({
                                  title: 'Confirm Removing Turn Row',
                                  description: `Remove row ${iss.row_number} from cleaned export? Original dataset remains untouched.`,
                                  confirmLabel: 'Remove Row',
                                  onConfirm: () =>
                                    handleDecide(sugg.id, 'approved', {
                                      selectedAction: 'remove_row',
                                      confirmDestructive: true,
                                    }),
                                })
                              }
                              className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700 hover:bg-rose-100"
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                              Remove Row
                            </button>
                          )}
                        </>
                      )}

                      {sugg && isApplied && (
                        <button
                          type="button"
                          disabled={undoing}
                          onClick={() => handleUndo({ suggestion_id: sugg.id, target_status: 'pending' })}
                          className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 px-3 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-100"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                          Undo
                        </button>
                      )}
                    </div>
                  </div>

                  {isEditing && (
                    <div className="flex flex-wrap items-center gap-2 border-t border-sky-100 pt-3">
                      <input
                        type="text"
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                        placeholder="Enter replacement value..."
                        className="h-9 flex-1 min-w-[220px] rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-xs text-[#101828]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          handleDecide(sugg.id, 'approved', {
                            selectedAction: 'edit_value',
                            editedValue: editDraft,
                          })
                        }
                        className="rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white"
                      >
                        Save &amp; Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => setEditingSuggestionId(null)}
                        className="rounded-xl border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700"
                      >
                        Cancel
                      </button>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Pagination */}
        {results.total_pages > 1 && (
          <div className="flex items-center justify-between rounded-2xl border border-sky-200/80 bg-white/95 px-5 py-3 text-xs shadow-card">
            <span className="text-ink-muted">
              Page {results.page} of {results.total_pages} ({results.total_filtered_issues} issues)
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={results.page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 font-semibold disabled:opacity-40"
              >
                <ChevronLeft className="h-3.5 w-3.5" />
                Prev
              </button>
              <button
                type="button"
                disabled={results.page >= results.total_pages}
                onClick={() => setPage((p) => Math.min(results.total_pages, p + 1))}
                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 font-semibold disabled:opacity-40"
              >
                Next
                <ChevronRight className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Evidence Detail Modal */}
        {detailModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/40 p-4">
            <div className="w-full max-w-xl rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-[#101828] flex items-center gap-2">
                  <ShieldAlert className="h-4 w-4 text-sky-600" />
                  Issue Evidence &amp; Reasoning
                </h3>
                <button
                  type="button"
                  onClick={() => setDetailModal(null)}
                  className="rounded-lg p-1 text-ink-subtle hover:bg-slate-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <div className="space-y-2 text-xs">
                <p>
                  <strong>Agent:</strong> {detailModal.issue.agent_name}
                </p>
                <p>
                  <strong>Explanation:</strong> {detailModal.issue.explanation}
                </p>
                <pre className="max-h-64 overflow-auto rounded-xl border border-sky-100 bg-[#F5FAFF] p-3 text-[11px] text-[#101828]">
                  {JSON.stringify(detailModal.issue.evidence || detailModal.issue.details || {}, null, 2)}
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* Keep One Occurrence Selector Modal */}
        {keepOneState && (
          <div
            data-testid="keep-one-modal"
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
          >
            <div className="w-full max-w-lg rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4">
              <div className="flex items-center justify-between">
                <h3 className="text-sm font-bold text-[#101828]">
                  Keep One Occurrence — Select Row to Retain
                </h3>
                <button
                  type="button"
                  onClick={() => setKeepOneState(null)}
                  className="rounded-lg p-1 text-ink-subtle hover:bg-slate-100"
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
              <p className="text-xs text-ink-muted">
                Choose the duplicate occurrence to keep in the cleaned dataset. All other occurrences below will be removed (original dataset stays immutable).
              </p>

              <div className="space-y-2 max-h-64 overflow-y-auto">
                {keepOneState.occurrences.map((occ) => {
                  const selected =
                    occ.row_number === keepOneState.retainedRowNumber &&
                    occ.record_id === keepOneState.retainedRecordId;
                  return (
                    <label
                      key={`${occ.record_id}-${occ.row_number}`}
                      className={`flex items-start gap-3 rounded-xl border p-3 text-xs cursor-pointer transition ${
                        selected
                          ? 'border-indigo-400 bg-indigo-50/70'
                          : 'border-sky-100 bg-[#F8FCFF] hover:bg-[#EAF6FF]'
                      }`}
                    >
                      <input
                        type="radio"
                        name="keep-one-occurrence"
                        checked={selected}
                        onChange={() =>
                          setKeepOneState((prev) => ({
                            ...prev,
                            retainedRowNumber: occ.row_number,
                            retainedRecordId: occ.record_id,
                          }))
                        }
                        className="mt-0.5"
                      />
                      <div className="min-w-0 flex-1">
                        <p className="font-semibold text-[#101828]">
                          Row {occ.row_number ?? '?'} ({occ.record_id})
                          {occ.is_first ? ' • Original (1st)' : ' • Duplicate Copy'}
                        </p>
                        {occ.conversation_id && (
                          <p className="text-[11px] text-ink-subtle">
                            Conv: {occ.conversation_id} {occ.turn_number ? `• Turn ${occ.turn_number}` : ''} {occ.speaker_role ? `• ${occ.speaker_role}` : ''}
                          </p>
                        )}
                        <p className="mt-1 text-[#101828] break-words">{occ.message || keepOneState.issue.original_value}</p>
                      </div>
                      <span
                        className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                          selected ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-700'
                        }`}
                      >
                        {selected ? 'Retain' : 'Remove'}
                      </span>
                    </label>
                  );
                })}
              </div>

              <div className="flex items-center justify-end gap-2 border-t border-sky-100 pt-3">
                <button
                  type="button"
                  onClick={() => setKeepOneState(null)}
                  className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={Boolean(busySuggestionId)}
                  onClick={() =>
                    handleDecide(keepOneState.suggestion.id, 'approved', {
                      selectedAction: 'keep_one',
                      retainedRecordId: keepOneState.retainedRecordId,
                      retainedRowNumber: keepOneState.retainedRowNumber,
                      confirmDestructive: true,
                    })
                  }
                  className="rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D2939]"
                >
                  Confirm Keep Row {keepOneState.retainedRowNumber ?? '?'}
                </button>
              </div>
            </div>
          </div>
        )}

        <ConfirmModal
          isOpen={Boolean(confirmModal)}
          title={confirmModal?.title || ''}
          description={confirmModal?.description || ''}
          confirmLabel={confirmModal?.confirmLabel || 'Confirm'}
          onConfirm={() => confirmModal?.onConfirm?.()}
          onCancel={() => setConfirmModal(null)}
          loading={Boolean(busySuggestionId)}
        />
      </PageTransition>
    </DashboardLayout>
  );
}
