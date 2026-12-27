import { useCallback, useEffect, useMemo, useState } from 'react';
import { Link, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  Check,
  CheckCheck,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Clock,
  Download,
  Edit3,
  Eye,
  History,
  Loader2,
  Play,
  RotateCcw,
  Search,
  ShieldAlert,
  Sparkles,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import TextQualityEvaluationSection from '../components/analysis/TextQualityEvaluationSection';
import KeepOneOccurrenceModal from '../components/analysis/KeepOneOccurrenceModal';
import {
  applyTextCorrections,
  bulkDecideTextSuggestions,
  decideTextSuggestion,
  downloadCleanedTextDataset,
  getTextAnalysisResults,
  getTextAnalysisStatus,
  getTextCorrectionHistory,
  getTextIssueDetail,
  undoTextCorrections,
} from '../services/textDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';

const TABS = [
  { id: 'missing_text', label: 'Missing Text', overviewKey: 'missing_text_count' },
  { id: 'duplicate_text', label: 'Duplicate Text', overviewKey: null },
  { id: 'text_noise', label: 'Text Noise', overviewKey: 'noise_issues_count' },
  { id: 'spelling_grammar', label: 'Spelling & Grammar', overviewKey: 'spelling_grammar_count' },
  { id: 'structure_label', label: 'Structure & Labels', overviewKey: 'structure_label_count' },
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

export default function TextAnalysisDashboardPage() {
  const { runId } = useParams();
  const toast = useToast();

  const [runStatus, setRunStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingIssues, setLoadingIssues] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [busySuggestionId, setBusySuggestionId] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [error, setError] = useState('');

  const [activeTab, setActiveTab] = useState('missing_text');
  const [dupTypeFilter, setDupTypeFilter] = useState('');
  const [severityFilter, setSeverityFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);

  const [editingSuggestionId, setEditingSuggestionId] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [keepOneState, setKeepOneState] = useState(null);
  const [confirmModal, setConfirmModal] = useState(null);

  const [selectedIssue, setSelectedIssue] = useState(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  const fetchResults = useCallback(
    async (targetPage = page, { silent = false } = {}) => {
      try {
        if (!silent) setLoadingIssues(true);
        const params = {
          page: targetPage,
          page_size: 15,
          category: activeTab,
        };
        if (activeTab === 'duplicate_text' && dupTypeFilter) {
          params.issue_type = dupTypeFilter;
        }
        if (severityFilter) params.severity = severityFilter;
        if (statusFilter) params.correction_status = statusFilter;
        if (searchQuery) params.search = searchQuery;

        const data = await getTextAnalysisResults(runId, params);
        setResults(data);
        setRunStatus(data.run);
      } catch (err) {
        setError(extractApiError(err, 'Failed to load text analysis results.'));
      } finally {
        setLoadingIssues(false);
        setLoading(false);
      }
    },
    [runId, activeTab, dupTypeFilter, severityFilter, statusFilter, searchQuery, page]
  );

  const loadHistory = useCallback(async () => {
    try {
      const h = await getTextCorrectionHistory(runId);
      setHistoryData(h);
    } catch {
      // Ignore non-critical history prefetch failure
    }
  }, [runId]);

  useEffect(() => {
    let active = true;
    let timer = null;

    const poll = async () => {
      try {
        const statusData = await getTextAnalysisStatus(runId);
        if (!active) return;
        setRunStatus(statusData);
        if (statusData.status === 'pending' || statusData.status === 'running') {
          setLoading(false);
          timer = setTimeout(poll, 1200);
        } else if (statusData.status === 'completed') {
          await Promise.all([fetchResults(1), loadHistory()]);
        } else {
          setLoading(false);
        }
      } catch (err) {
        if (active) {
          setError(extractApiError(err, 'Failed to fetch analysis status.'));
          setLoading(false);
        }
      }
    };

    poll();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [runId]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (runStatus?.status === 'completed') {
      fetchResults(page);
    }
  }, [activeTab, dupTypeFilter, severityFilter, statusFilter, searchQuery, page]); // eslint-disable-line react-hooks/exhaustive-deps

  const suggestions = useMemo(() => results?.suggestions || [], [results?.suggestions]);

  // Stable ID mapping: link every detected issue card strictly by suggestion.issue_id === issue.id
  const suggestionByIssueId = useMemo(() => {
    const map = new Map();
    for (const s of suggestions) {
      if (s.issue_id !== null && s.issue_id !== undefined) {
        map.set(s.issue_id, s);
      }
    }
    return map;
  }, [suggestions]);

  // Category-level actionable (pending + approved) counts mirroring Tabular tab badges
  const categoryActionableCounts = useMemo(() => {
    const map = {};
    for (const tab of TABS) {
      map[tab.id] = 0;
    }
    for (const s of suggestions) {
      if (s.status === 'pending' || s.status === 'approved') {
        map[s.issue_category] = (map[s.issue_category] || 0) + 1;
      }
    }
    return map;
  }, [suggestions]);

  // Safe bulk-approvable pending IDs strictly inside the currently selected category tab
  const safeCategoryPendingIds = useMemo(() => {
    return suggestions
      .filter(
        (s) =>
          s.issue_category === activeTab &&
          s.status === 'pending' &&
          !s.requires_manual_review &&
          s.issue_type !== 'semantic_duplicate' &&
          (s.confidence ?? 0) >= 0.85
      )
      .map((s) => s.id);
  }, [suggestions, activeTab]);

  const handleOpenIssueDetail = async (issueId) => {
    try {
      setLoadingDetail(true);
      const detail = await getTextIssueDetail(runId, issueId);
      setSelectedIssue(detail);
    } catch (err) {
      setError(extractApiError(err, 'Failed to fetch issue details.'));
    } finally {
      setLoadingDetail(false);
    }
  };

  const handleDecideSuggestion = async (
    suggestionId,
    decision,
    {
      editedText = null,
      selectedAction = null,
      retainedRecordId = null,
      retainedRowNumber = null,
      confirmDestructive = false,
    } = {}
  ) => {
    if (busySuggestionId === suggestionId) return;
    try {
      setBusySuggestionId(suggestionId);
      await decideTextSuggestion(suggestionId, {
        decision,
        edited_text: editedText,
        selected_action: selectedAction,
        retained_record_id: retainedRecordId,
        retained_row_number: retainedRowNumber,
        confirm_destructive: confirmDestructive,
      });
      toast.success(
        editedText !== null
          ? 'Custom text saved & approved.'
          : selectedAction === 'keep_both'
          ? 'Approved to keep both records unchanged.'
          : selectedAction === 'keep_one'
          ? 'Approved: Keep selected occurrence & remove duplicate copy.'
          : selectedAction === 'keep_original_delete_copy' || selectedAction === 'delete_copies'
          ? 'Approved: Keep original & delete duplicate copy.'
          : selectedAction === 'delete_both'
          ? 'Approved: Delete both matched records (staged for Apply).'
          : selectedAction === 'delete_row'
          ? 'Approved: Delete entire row (staged for Apply).'
          : `Suggestion ${decision}.`,
        'Decision Saved'
      );
      setEditingSuggestionId(null);
      setEditDraft('');
      setKeepOneState(null);
      setConfirmModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update correction decision.'));
    } finally {
      setBusySuggestionId(null);
    }
  };

  const requestDeleteRowConfirm = (issue, linkedSugg) => {
    setConfirmModal({
      title: 'Confirm Delete Entire Row',
      description: `This will delete the entire row for Record ${issue.record_id} (Row ${
        issue.row_number ?? 'N/A'
      }) when you apply approved corrections.`,
      affectedText: `Record to delete: ${issue.record_id} (Row ${issue.row_number ?? 'N/A'}) — "${
        issue.original_text === null
          ? '[NULL]'
          : issue.original_text === ''
          ? '[EMPTY]'
          : issue.original_text
      }"`,
      confirmLabel: 'Confirm Delete Row',
      onConfirm: () =>
        handleDecideSuggestion(linkedSugg.id, 'approved', {
          selectedAction: 'delete_row',
          confirmDestructive: true,
        }),
    });
  };

  const requestDeleteBothConfirm = (issue, linkedSugg) => {
    const anchorRow =
      linkedSugg?.evidence?.reference_values?.anchor_row_number ??
      issue.details?.anchor_row_number ??
      'N/A';
    setConfirmModal({
      title: 'Confirm Delete Both Duplicate Records',
      description:
        'Destructive Action: Both the original preserved record and the duplicate copy will be permanently removed from the cleaned dataset (original dataset remains untouched).',
      affectedText: `Records to delete: Record ${
        issue.matched_record_id || 'Anchor'
      } (Row ${anchorRow}) AND Record ${issue.record_id} (Row ${issue.row_number ?? 'N/A'}).`,
      confirmLabel: 'Confirm Delete Both',
      onConfirm: () =>
        handleDecideSuggestion(linkedSugg.id, 'approved', {
          selectedAction: 'delete_both',
          confirmDestructive: true,
        }),
    });
  };

  const handleBulkApproveSafe = async () => {
    if (safeCategoryPendingIds.length === 0) return;
    try {
      const res = await bulkDecideTextSuggestions(runId, {
        suggestion_ids: safeCategoryPendingIds,
        decision: 'approved',
      });
      toast.success(res.message || 'Safe fixes approved.', 'Bulk Decision Saved');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Bulk approval failed.'));
    }
  };

  const executeApplyCorrections = async () => {
    if (applying) return;
    try {
      setApplying(true);
      const res = await applyTextCorrections(runId);
      toast.success(res.message, 'Cleaned Dataset Saved');
      setConfirmModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to apply approved text corrections.'));
    } finally {
      setApplying(false);
    }
  };

  const handleApplyCorrections = async () => {
    if (applying) return;
    const approvedList = suggestions.filter((s) => s.status === 'approved');
    const destructiveCount = approvedList.filter((s) =>
      ['delete_row', 'remove_empty_record', 'keep_original_delete_copy', 'remove_duplicate_record', 'delete_both'].includes(
        s.recommended_action
      )
    ).length;

    if (destructiveCount > 0) {
      setConfirmModal({
        title: 'Confirm Applying Corrections & Row Deletions',
        description: `You have ${approvedList.length} approved correction(s), including ${destructiveCount} deletion action(s). Apply them to a new cleaned export now?`,
        affectedText:
          'Original dataset stays 100% preserved. You can undo any applied batch cleanly at any time.',
        confirmLabel: `Apply ${approvedList.length} Correction(s)`,
        onConfirm: executeApplyCorrections,
      });
      return;
    }

    await executeApplyCorrections();
  };

  const handleUndoCorrections = async (payload) => {
    if (undoing) return;
    try {
      setUndoing(true);
      const res = await undoTextCorrections(runId, payload);
      toast.info(res.message, 'Corrections Reverted');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to undo corrections.'));
    } finally {
      setUndoing(false);
    }
  };

  const handleDownloadCleaned = async (exp) => {
    try {
      await downloadCleanedTextDataset(runId, exp.filename, exp.id);
      toast.success(`Downloaded "${exp.filename}".`, 'Download Complete');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download cleaned text dataset.'));
    }
  };

  if (loading && !runStatus) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading text detection run...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (runStatus && (runStatus.status === 'pending' || runStatus.status === 'running')) {
    const agentEntries = Object.entries(runStatus.agent_states || {});
    return (
      <DashboardLayout>
        <div className="max-w-4xl mx-auto space-y-6">
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 space-y-4 shadow-card">
            <div className="flex items-center gap-3">
              <Loader2 className="w-6 h-6 animate-spin text-sky-600" />
              <div>
                <h1 className="text-xl font-bold text-[#101828]">
                  Running Text Quality Detection Pipeline
                </h1>
                <p className="text-xs text-ink-muted mt-0.5">
                  Current Stage:{' '}
                  <span className="text-sky-700 font-semibold">{runStatus.current_stage}</span>
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-2">
              {agentEntries.map(([name, state]) => (
                <div
                  key={name}
                  className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-1.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-semibold text-[#101828]">{name}</span>
                    {state.status === 'completed' ? (
                      <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
                    ) : state.status === 'failed' ? (
                      <XCircle className="w-4 h-4 text-rose-600 shrink-0" />
                    ) : (
                      <Clock className="w-4 h-4 text-amber-600 shrink-0" />
                    )}
                  </div>
                  <p className="text-xs text-ink-muted">
                    Status:{' '}
                    <span className="capitalize font-medium text-[#101828]">{state.status}</span>
                  </p>
                </div>
              ))}
            </div>
          </div>
        </div>
      </DashboardLayout>
    );
  }

  if (runStatus?.status === 'failed') {
    return (
      <DashboardLayout>
        <div className="max-w-3xl mx-auto space-y-4">
          <Link
            to="/datasets"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Datasets
          </Link>
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 space-y-2">
            <h2 className="text-lg font-semibold text-rose-800 flex items-center gap-2">
              <XCircle className="w-5 h-5" />
              Text Detection Run Failed
            </h2>
            <p className="text-sm text-rose-700">{runStatus.error_message || 'Unknown error'}</p>
          </div>
        </div>
      </DashboardLayout>
    );
  }

  const overview = results?.overview || {};
  const dataset = results?.dataset;
  const issues = results?.issues || [];
  const suggestionCounts = results?.suggestion_counts || {
    pending: 0,
    approved: 0,
    rejected: 0,
    applied: 0,
  };
  const cleanedExports = results?.cleaned_exports || [];
  const activeExport = cleanedExports.find((e) => e.is_active);
  const historyBatches = historyData?.history_batches || [];
  const decisionLogs = historyData?.decision_logs || [];
  const totalFiltered = results?.total_filtered_issues || 0;
  const totalPages = results?.total_pages || 1;
  const hasSuggestions = suggestions.length > 0;
  const duplicateDetectedCount =
    (overview.exact_duplicate_count || 0) +
    (overview.normalized_duplicate_count || 0) +
    (overview.semantic_duplicate_count || 0);

  const overviewCards = [
    { label: 'Total Records', value: overview.total_records ?? 0 },
    { label: 'Total Issues Detected', value: overview.total_issues ?? 0, accent: 'text-sky-700' },
    { label: 'Missing Text', value: overview.missing_text_count ?? 0 },
    { label: 'Exact Duplicates', value: overview.exact_duplicate_count ?? 0 },
    { label: 'Normalized Duplicates', value: overview.normalized_duplicate_count ?? 0 },
    { label: 'Semantic Duplicates', value: overview.semantic_duplicate_count ?? 0 },
    { label: 'Noise Issues', value: overview.noise_issues_count ?? 0 },
    { label: 'Spelling & Grammar', value: overview.spelling_grammar_count ?? 0 },
    { label: 'Structure & Labels', value: overview.structure_label_count ?? 0 },
  ];

  const selectedLinkedSuggestion = selectedIssue
    ? suggestionByIssueId.get(selectedIssue.id) || null
    : null;

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        {/* Top Header + Inline Apply / Download / History Actions */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <div>
            <Link
              to={dataset ? `/text-datasets/${dataset.id}` : '/datasets'}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800 mb-1.5"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Dataset Preview
            </Link>
            <h1 className="text-2xl font-bold text-[#101828]">
              Text Quality Detection &amp; Inline Correction
            </h1>
            <p className="text-xs text-ink-muted mt-1">
              Dataset: <strong className="text-[#101828]">{dataset?.filename || `#${runId}`}</strong>{' '}
              &bull; Text Field: <strong className="text-sky-700">{runStatus?.text_column}</strong>
              {runStatus?.label_column && (
                <>
                  {' '}
                  &bull; Label Field:{' '}
                  <strong className="text-sky-700">{runStatus.label_column}</strong>
                </>
              )}{' '}
              &bull; Original dataset preserved unchanged
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={handleApplyCorrections}
              disabled={applying || (suggestionCounts.approved ?? 0) === 0}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 disabled:opacity-45 px-4 py-2 text-xs font-semibold text-white shadow-sm transition"
            >
              {applying ? (
                <Loader2 className="w-3.5 h-3.5 animate-spin" />
              ) : (
                <Play className="w-3.5 h-3.5" />
              )}
              Apply Approved Corrections ({suggestionCounts.approved ?? 0})
            </button>

            {activeExport && (
              <button
                type="button"
                onClick={() => handleDownloadCleaned(activeExport)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] hover:bg-[#1D2939] px-4 py-2 text-xs font-semibold text-white shadow-sm transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download Cleaned ({activeExport.file_type.toUpperCase()})
              </button>
            )}

            <button
              type="button"
              onClick={() => {
                loadHistory();
                setHistoryOpen(true);
              }}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3.5 py-2 text-xs font-semibold text-[#101828]"
            >
              <History className="w-3.5 h-3.5 text-sky-600" />
              History &amp; Undo
              {(historyBatches.length > 0 || (suggestionCounts.applied ?? 0) > 0) && (
                <span className="ml-0.5 rounded-full bg-sky-100 px-1.5 py-0.5 text-[10px] font-bold text-sky-800">
                  {historyBatches.length}
                </span>
              )}
            </button>

            <Link
              to="/analysis"
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] px-3.5 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
            >
              All Analysis Runs
            </Link>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {overview.semantic_error && (
          <div className="rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-900 flex items-start gap-2.5">
            <ShieldAlert className="w-4 h-4 shrink-0 mt-0.5 text-amber-700" />
            <span>{overview.semantic_error}</span>
          </div>
        )}

        {/* 9 Overview Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 xl:grid-cols-9 gap-3">
          {overviewCards.map((card) => (
            <div
              key={card.label}
              className="rounded-2xl border border-sky-200/80 bg-white/95 p-3.5 shadow-card"
            >
              <p className="text-[11px] text-ink-subtle leading-tight">{card.label}</p>
              <p className={`text-xl font-bold mt-1.5 ${card.accent || 'text-[#101828]'}`}>
                {card.value}
              </p>
            </div>
          ))}
        </div>

        {/* Before & After Data Quality Evaluation */}
        <TextQualityEvaluationSection qualityEvaluation={results?.quality_evaluation} />

        {/* Navigation Strip (5 Detection Tabs) + Persisted Correction Status Counts */}
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3">
          <div className="flex items-center gap-2 overflow-x-auto pb-1">
            {TABS.map((tab) => {
              const detectedTotal =
                tab.id === 'duplicate_text'
                  ? duplicateDetectedCount
                  : overview[tab.overviewKey] ?? 0;
              const badgeCount = hasSuggestions
                ? categoryActionableCounts[tab.id] ?? 0
                : detectedTotal;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.id);
                    setDupTypeFilter('');
                    setPage(1);
                  }}
                  title={`${badgeCount} actionable / ${detectedTotal} total detected`}
                  className={`inline-flex items-center gap-2 px-4 py-2.5 rounded-xl text-xs font-semibold whitespace-nowrap transition border ${
                    active
                      ? 'bg-[#101828] border-[#101828] text-white shadow-sm'
                      : 'bg-white border-sky-200/80 text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                  }`}
                >
                  <span>{tab.label}</span>
                  <span
                    className={`px-2 py-0.5 rounded-full text-[11px] ${
                      active ? 'bg-white/20 text-white' : 'bg-[#F5FAFF] text-[#101828]'
                    }`}
                  >
                    {badgeCount}
                  </span>
                </button>
              );
            })}
          </div>

          {hasSuggestions && (
            <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-sky-200/80 bg-white/95 px-3 py-2 text-[11px] shadow-card shrink-0">
              <span className="font-semibold text-ink-subtle mr-1">Corrections:</span>
              <span className="rounded-md border border-amber-200 bg-amber-50 px-2 py-0.5 font-semibold text-amber-800">
                Pending {suggestionCounts.pending ?? 0}
              </span>
              <span className="rounded-md border border-sky-200 bg-sky-50 px-2 py-0.5 font-semibold text-sky-800">
                Approved {suggestionCounts.approved ?? 0}
              </span>
              <span className="rounded-md border border-rose-200 bg-rose-50 px-2 py-0.5 font-semibold text-rose-800">
                Rejected {suggestionCounts.rejected ?? 0}
              </span>
              <span className="rounded-md border border-emerald-200 bg-emerald-50 px-2 py-0.5 font-semibold text-emerald-800">
                Applied {suggestionCounts.applied ?? 0}
              </span>
            </div>
          )}
        </div>

        {/* Search, Category/Status Filters & Safe Bulk Action Toolbar */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card flex flex-col lg:flex-row gap-3 items-stretch lg:items-center justify-between">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setSearchQuery(searchInput);
              setPage(1);
            }}
            className="flex gap-2 flex-1 max-w-lg"
          >
            <div className="relative flex-1">
              <Search className="w-4 h-4 text-sky-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                placeholder="Search record ID, text snippet, explanation, or issue type..."
                className="w-full h-10 pl-9 pr-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs text-[#101828] placeholder:text-ink-subtle focus:outline-none focus:border-brand-400"
              />
            </div>
            <button
              type="submit"
              className="px-4 py-2 rounded-xl bg-[#101828] hover:bg-[#1D2939] text-xs font-semibold text-white"
            >
              Search
            </button>
          </form>

          <div className="flex flex-wrap items-center gap-2">
            {activeTab === 'duplicate_text' && (
              <select
                value={dupTypeFilter}
                onChange={(e) => {
                  setDupTypeFilter(e.target.value);
                  setPage(1);
                }}
                className="h-10 px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs font-semibold text-[#101828] focus:outline-none focus:border-brand-400"
              >
                <option value="">All Duplicate Types</option>
                <option value="exact_duplicate">Exact Duplicates</option>
                <option value="normalized_duplicate">Normalized Duplicates</option>
                <option value="semantic_duplicate">Semantic Duplicates (Manual Review)</option>
              </select>
            )}

            <select
              value={severityFilter}
              onChange={(e) => {
                setSeverityFilter(e.target.value);
                setPage(1);
              }}
              className="h-10 px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs font-semibold text-[#101828] focus:outline-none focus:border-brand-400"
            >
              <option value="">All Severities</option>
              <option value="high">High Severity</option>
              <option value="medium">Medium Severity</option>
              <option value="low">Low Severity</option>
            </select>

            {hasSuggestions && (
              <select
                value={statusFilter}
                onChange={(e) => {
                  setStatusFilter(e.target.value);
                  setPage(1);
                }}
                className="h-10 px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs font-semibold text-[#101828] focus:outline-none focus:border-brand-400"
              >
                <option value="">All Correction Statuses</option>
                <option value="actionable">Unresolved (Pending / Approved)</option>
                <option value="pending">Pending</option>
                <option value="approved">Approved</option>
                <option value="rejected">Rejected</option>
                <option value="applied">Applied</option>
              </select>
            )}

            {safeCategoryPendingIds.length > 0 && (
              <button
                type="button"
                onClick={handleBulkApproveSafe}
                className="inline-flex items-center gap-1.5 h-10 px-3.5 rounded-xl bg-sky-700 hover:bg-sky-800 text-xs font-semibold text-white shadow-sm"
                title="Approves only high-confidence deterministic fixes in this category; skips semantic duplicates and manual-review items."
              >
                <CheckCheck className="w-3.5 h-3.5" />
                Bulk Approve Safe ({safeCategoryPendingIds.length})
              </button>
            )}
          </div>
        </div>

        {/* Active Cleaned Export Banner (when present) */}
        {activeExport && (
          <div className="rounded-2xl border border-emerald-200 bg-emerald-50/80 px-5 py-3.5 flex flex-wrap items-center justify-between gap-3 text-xs">
            <div className="flex items-center gap-2.5 text-emerald-900">
              <CheckCircle2 className="w-4 h-4 text-emerald-600 shrink-0" />
              <span>
                Cleaned dataset <strong>{activeExport.filename}</strong> ({activeExport.total_records}{' '}
                records, {activeExport.applied_count} applied corrections) is ready — original file
                remains untouched.
              </span>
            </div>
            <div className="flex items-center gap-2">
              <button
                type="button"
                onClick={() => handleDownloadCleaned(activeExport)}
                className="inline-flex items-center gap-1.5 rounded-lg bg-emerald-700 hover:bg-emerald-800 px-3 py-1.5 text-xs font-semibold text-white"
              >
                <Download className="w-3.5 h-3.5" />
                Download Cleaned
              </button>
              <button
                type="button"
                disabled={undoing}
                onClick={() =>
                  handleUndoCorrections({
                    export_id: activeExport.id,
                    target_status: 'pending',
                  })
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-300 bg-white hover:bg-emerald-100/60 px-3 py-1.5 text-xs font-semibold text-emerald-900 disabled:opacity-50"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Undo Latest Batch
              </button>
            </div>
          </div>
        )}

        {/* Issues List with Inline Correction Cards */}
        {loadingIssues ? (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 flex items-center justify-center gap-2.5 text-ink-muted text-sm shadow-card">
            <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
            <span>Loading issues...</span>
          </div>
        ) : issues.length === 0 ? (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 text-center space-y-2 shadow-card">
            <CheckCircle2 className="w-8 h-8 text-emerald-600 mx-auto" />
            <p className="text-sm font-semibold text-[#101828]">
              No issues found in this category matching your filters.
            </p>
          </div>
        ) : (
          <div className="space-y-3">
            {issues.map((issue) => {
              const linkedSugg = suggestionByIssueId.get(issue.id) || null;
              const isMissingCat = issue.issue_category === 'missing_text';
              const isDuplicateCat = issue.issue_category === 'duplicate_text';
              const isEmptyOrWhitespace = [
                'empty_string',
                'empty_document',
                'whitespace_only',
              ].includes(issue.issue_type);
              const isCrossRowDup = Boolean(
                isDuplicateCat &&
                  issue.matched_record_id &&
                  issue.details?.duplicate_method !== 'intra_record_sentence'
              );
              const isSemantic = issue.issue_type === 'semantic_duplicate';
              const isNormalized = issue.issue_type === 'normalized_duplicate';
              const isExactDup = issue.issue_type === 'exact_duplicate' && isCrossRowDup;
              const hasPair = Boolean(issue.matched_record_id || issue.matched_text);
              const suggStatus = linkedSugg?.status || null;
              const activeAction = linkedSugg?.recommended_action || '';
              const isApplied = suggStatus === 'applied';
              const isBusy = linkedSugg ? busySuggestionId === linkedSugg.id : false;
              const isEditing = linkedSugg ? editingSuggestionId === linkedSugg.id : false;
              const anchorRow =
                linkedSugg?.evidence?.reference_values?.anchor_row_number ??
                issue.details?.anchor_row_number ??
                null;
              const effectiveSuggestionText = linkedSugg
                ? linkedSugg.edited_text !== null && linkedSugg.edited_text !== undefined
                  ? linkedSugg.edited_text
                  : linkedSugg.suggested_text
                : issue.suggested_correction;
              const confidencePct =
                linkedSugg?.confidence !== null && linkedSugg?.confidence !== undefined
                  ? Math.round(linkedSugg.confidence * 100)
                  : null;

              return (
                <div
                  key={issue.id}
                  data-issue-id={issue.id}
                  data-suggestion-id={linkedSugg?.id ?? ''}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 space-y-3.5 shadow-card"
                >
                  {/* Card Header Row */}
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="px-2.5 py-0.5 rounded-md bg-[#F5FAFF] border border-sky-200 font-mono text-xs font-semibold text-sky-700">
                        Record: {issue.record_id}
                      </span>
                      {issue.row_number !== null && issue.row_number !== undefined && (
                        <span className="text-xs text-ink-subtle">Row {issue.row_number}</span>
                      )}
                      <span className="px-2.5 py-0.5 rounded-md bg-indigo-50 text-indigo-700 text-xs font-semibold">
                        {issue.issue_type.replace(/_/g, ' ')}
                      </span>
                      <span
                        className={`px-2 py-0.5 rounded-md border text-xs font-semibold uppercase ${
                          SEVERITY_BADGE[issue.severity] || SEVERITY_BADGE.low
                        }`}
                      >
                        {issue.severity}
                      </span>
                      {confidencePct !== null && (
                        <span className="px-2 py-0.5 rounded-md border border-slate-200 bg-slate-50 text-slate-700 text-xs font-semibold">
                          Confidence: {confidencePct}%
                        </span>
                      )}
                      {suggStatus && (
                        <span
                          className={`px-2.5 py-0.5 rounded-md border text-xs font-semibold uppercase ${
                            STATUS_BADGE[suggStatus] || STATUS_BADGE.pending
                          }`}
                        >
                          {suggStatus}
                        </span>
                      )}
                      {issue.similarity_score !== null && issue.similarity_score !== undefined && (
                        <span className="px-2.5 py-0.5 rounded-md bg-purple-50 border border-purple-200 text-purple-800 text-xs font-semibold">
                          Similarity: {(issue.similarity_score * 100).toFixed(1)}%
                        </span>
                      )}
                      {(isSemantic || linkedSugg?.requires_manual_review) && (
                        <span className="px-2 py-0.5 rounded-md bg-amber-50 border border-amber-200 text-amber-800 text-[11px] font-semibold">
                          Manual Review Required
                        </span>
                      )}
                    </div>

                    <div className="flex items-center gap-3">
                      <span className="text-xs text-ink-subtle">{issue.agent_name}</span>
                      <button
                        type="button"
                        onClick={() => handleOpenIssueDetail(issue.id)}
                        className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] text-xs font-semibold text-[#101828]"
                      >
                        <Eye className="w-3.5 h-3.5 text-sky-600" />
                        View Details
                      </button>
                    </div>
                  </div>

                  {/* Reasoning & Evidence Summary */}
                  <div className="rounded-xl bg-[#F8FBFF] border border-sky-100 px-3.5 py-2.5 space-y-1">
                    <p className="text-xs text-[#101828]">
                      <span className="font-semibold text-sky-800">Reasoning: </span>
                      {linkedSugg?.reasoning || issue.explanation}
                    </p>
                    {linkedSugg?.evidence && (
                      <p className="text-[11px] text-ink-subtle flex flex-wrap gap-x-3 gap-y-0.5">
                        {linkedSugg.recommended_action && (
                          <span>
                            Action:{' '}
                            <strong className="text-[#101828]">
                              {linkedSugg.recommended_action.replace(/_/g, ' ')}
                            </strong>
                          </span>
                        )}
                        {linkedSugg.evidence.rule_applied && (
                          <span>
                            Rule:{' '}
                            <strong className="text-[#101828]">
                              {String(linkedSugg.evidence.rule_applied)}
                            </strong>
                          </span>
                        )}
                        {linkedSugg.evidence.anchor_record_id && (
                          <span>
                            Preserved Anchor:{' '}
                            <strong className="text-[#101828]">
                              Record {String(linkedSugg.evidence.anchor_record_id)}
                            </strong>
                          </span>
                        )}
                      </p>
                    )}
                  </div>

                  {/* Original vs Matched / Suggested Content */}
                  {hasPair ? (
                    <div className="space-y-2.5">
                      <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                        <div className="rounded-xl bg-[#F7FBFF] border border-sky-200 p-3 space-y-1">
                          <p className="text-[11px] uppercase text-ink-subtle font-semibold">
                            Duplicate Copy Candidate &bull; Record {issue.record_id}
                            {issue.row_number ? ` (Row ${issue.row_number})` : ''}
                          </p>
                          <p className="text-xs text-[#101828] whitespace-pre-wrap break-words">
                            {issue.original_text || '[empty]'}
                          </p>
                        </div>
                        <div className="rounded-xl bg-indigo-50/50 border border-indigo-200 p-3 space-y-1">
                          <p className="text-[11px] uppercase text-indigo-700 font-semibold">
                            Original Preserved Record &bull; Record {issue.matched_record_id || 'Anchor'}
                            {anchorRow ? ` (Row ${anchorRow})` : ''}
                          </p>
                          <p className="text-xs text-[#101828] whitespace-pre-wrap break-words">
                            {issue.matched_text || '[empty]'}
                          </p>
                        </div>
                      </div>

                      <div
                        className={`rounded-xl border p-3 text-xs ${
                          activeAction === 'delete_both'
                            ? 'bg-rose-50/90 border-rose-200 text-rose-900'
                            : activeAction === 'keep_both'
                            ? 'bg-sky-50/80 border-sky-200 text-sky-950'
                            : isSemantic || isNormalized
                            ? 'bg-amber-50/80 border-amber-200 text-amber-900'
                            : 'bg-emerald-50/80 border-emerald-200 text-emerald-950'
                        }`}
                      >
                        <p className="text-[11px] uppercase font-semibold flex items-center gap-1.5 mb-0.5">
                          <Sparkles className="w-3.5 h-3.5" />
                          {activeAction === 'delete_both'
                            ? 'Selected Resolution: Delete Both Matched Records'
                            : activeAction === 'keep_both'
                            ? 'Selected Resolution: Keep Both Records (No Modification)'
                            : activeAction === 'keep_original_delete_copy' ||
                              activeAction === 'remove_duplicate_record'
                            ? isExactDup
                              ? 'Default Recommendation: Keep Original & Delete Copy'
                              : 'Selected Resolution: Keep Original & Delete Copy'
                            : isSemantic
                            ? 'Semantic Duplicate — Manual Review Only (Safe Default: Keep Both)'
                            : isNormalized
                            ? 'Normalized Duplicate — Manual Review Required'
                            : 'Duplicate Handling'}
                        </p>
                        <p>
                          {linkedSugg?.edited_text
                            ? `Edited replacement text: ${linkedSugg.edited_text}`
                            : activeAction === 'delete_both'
                            ? `Both Record ${issue.matched_record_id || 'Anchor'} and Record ${issue.record_id} will be deleted on Apply.`
                            : activeAction === 'keep_both'
                            ? `Both Record ${issue.matched_record_id || 'Anchor'} and Record ${issue.record_id} will be preserved intact.`
                            : activeAction === 'keep_original_delete_copy' ||
                              activeAction === 'remove_duplicate_record'
                            ? `Preserves original Record ${issue.matched_record_id || 'Anchor'} and removes duplicate copy Record ${issue.record_id}.`
                            : isSemantic
                            ? 'Never automatically deleted. Choose Keep Both (safe default), Keep Original & Delete Copy, or Delete Both.'
                            : isNormalized
                            ? 'Review casing/whitespace differences above and choose Keep Original & Delete Copy, Keep Both, or Delete Both.'
                            : effectiveSuggestionText || 'Select a duplicate resolution option below.'}
                        </p>
                      </div>
                    </div>
                  ) : (
                    <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                      <div className="rounded-xl bg-[#F7FBFF] border border-sky-100 p-3 space-y-1">
                        <p className="text-[11px] uppercase text-ink-subtle font-semibold">
                          Original Text (Preserved)
                        </p>
                        <p className="text-xs text-[#101828] whitespace-pre-wrap break-words">
                          {issue.original_text === null
                            ? '[NULL]'
                            : issue.original_text === ''
                            ? '[EMPTY STRING]'
                            : issue.original_text.trim() === ''
                            ? `[WHITESPACE ONLY (${issue.original_text.length} chars)]`
                            : issue.original_text}
                        </p>
                      </div>

                      <div
                        className={`rounded-xl border p-3 space-y-1 ${
                          activeAction === 'delete_row' || activeAction === 'remove_empty_record'
                            ? 'bg-rose-50/80 border-rose-200'
                            : 'bg-emerald-50/80 border-emerald-200'
                        }`}
                      >
                        <p
                          className={`text-[11px] uppercase font-semibold flex items-center gap-1.5 ${
                            activeAction === 'delete_row' || activeAction === 'remove_empty_record'
                              ? 'text-rose-800'
                              : 'text-emerald-800'
                          }`}
                        >
                          {activeAction === 'delete_row' || activeAction === 'remove_empty_record' ? (
                            <Trash2 className="w-3.5 h-3.5" />
                          ) : (
                            <Sparkles className="w-3.5 h-3.5" />
                          )}
                          {activeAction === 'delete_row' || activeAction === 'remove_empty_record'
                            ? isEmptyOrWhitespace
                              ? 'Suggested Action: Delete Entire Row'
                              : 'Selected Action: Delete Entire Row'
                            : `Suggested Correction ${
                                linkedSugg?.edited_text ? '(Edited)' : isApplied ? '(Applied)' : ''
                              }`}
                        </p>
                        <p
                          className={`text-xs whitespace-pre-wrap break-words ${
                            activeAction === 'delete_row' || activeAction === 'remove_empty_record'
                              ? 'text-rose-950'
                              : 'text-emerald-950'
                          }`}
                        >
                          {activeAction === 'delete_row' || activeAction === 'remove_empty_record'
                            ? `Deletes entire Row ${issue.row_number ?? 'N/A'} (Record ${issue.record_id}) from cleaned dataset, or click Edit to supply text.`
                            : effectiveSuggestionText !== null &&
                              effectiveSuggestionText !== undefined &&
                              effectiveSuggestionText !== ''
                            ? effectiveSuggestionText
                            : isMissingCat
                            ? 'Choose Fill Missing Text to enter a replacement value, Delete Row, or Reject.'
                            : '[Review required — click Edit Suggestion to supply value]'}
                        </p>
                      </div>
                    </div>
                  )}

                  {/* Inline Edit Suggestion Box (when editing or filling missing text on this card) */}
                  {isEditing && linkedSugg && (
                    <div className="rounded-xl border border-sky-300 bg-[#F4FAFF] p-3.5 space-y-2.5">
                      <label className="block text-xs font-semibold text-[#101828]">
                        {isMissingCat
                          ? `Enter Replacement Text for Record ${issue.record_id}`
                          : `Edit Corrected Text for Record ${issue.record_id}`}
                      </label>
                      <textarea
                        rows={2}
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                        placeholder={
                          isMissingCat
                            ? 'Enter valid non-empty replacement text...'
                            : 'Enter custom corrected value...'
                        }
                        className="w-full rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs text-[#101828] focus:outline-none focus:border-sky-500"
                      />
                      <div className="flex flex-wrap items-center gap-2">
                        <button
                          type="button"
                          disabled={isBusy || (isMissingCat && editDraft.trim() === '')}
                          onClick={() =>
                            handleDecideSuggestion(linkedSugg.id, 'approved', {
                              editedText: editDraft,
                              selectedAction: isMissingCat ? 'fill_missing_text' : null,
                            })
                          }
                          className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 hover:bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
                        >
                          <Check className="w-3.5 h-3.5" />
                          {isMissingCat ? 'Save Fill & Approve' : 'Save Edit & Approve'}
                        </button>
                        <button
                          type="button"
                          onClick={() => {
                            setEditingSuggestionId(null);
                            setEditDraft('');
                          }}
                          className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-[#101828]"
                        >
                          Cancel
                        </button>
                      </div>
                    </div>
                  )}

                  {/* Inline Card Actions */}
                  {linkedSugg && (
                    <div className="flex flex-wrap items-center justify-between gap-2 pt-2 border-t border-sky-100">
                      <div className="text-[11px] text-ink-subtle">
                        Suggestion #{linkedSugg.id} &bull; Linked Issue #{issue.id}
                        {Array.isArray(linkedSugg.evidence?.affected_record_ids) &&
                          linkedSugg.evidence.affected_record_ids.length > 0 && (
                            <span>
                              {' '}
                              &bull; Affects:{' '}
                              <strong className="text-[#101828]">
                                {linkedSugg.evidence.affected_record_ids.join(', ')}
                              </strong>
                            </span>
                          )}
                        {linkedSugg.applied_at && (
                          <span>
                            {' '}
                            &bull; Applied {new Date(linkedSugg.applied_at).toLocaleString()}
                          </span>
                        )}
                      </div>

                      <div className="flex flex-wrap items-center gap-2">
                        {isApplied ? (
                          <button
                            type="button"
                            disabled={undoing}
                            onClick={() =>
                              handleUndoCorrections({
                                suggestion_ids: [linkedSugg.id],
                                target_status: 'pending',
                              })
                            }
                            className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900 disabled:opacity-50"
                          >
                            <RotateCcw className="w-3.5 h-3.5" />
                            Undo Correction
                          </button>
                        ) : isMissingCat && isEmptyOrWhitespace ? (
                          <>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => {
                                setEditingSuggestionId(linkedSugg.id);
                                setEditDraft(linkedSugg.edited_text ?? '');
                              }}
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                            >
                              <Edit3 className="w-3.5 h-3.5 text-sky-600" />
                              Edit
                            </button>

                            <button
                              type="button"
                              disabled={
                                isBusy ||
                                (suggStatus === 'approved' && activeAction === 'delete_row')
                              }
                              onClick={() => requestDeleteRowConfirm(issue, linkedSugg)}
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' && activeAction === 'delete_row'
                                  ? 'bg-rose-700 text-white opacity-80 cursor-default'
                                  : 'bg-rose-600 hover:bg-rose-700 text-white'
                              } disabled:opacity-50`}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                              {suggStatus === 'approved' && activeAction === 'delete_row'
                                ? 'Delete Row Approved'
                                : 'Delete Row'}
                            </button>

                            <button
                              type="button"
                              disabled={isBusy || suggStatus === 'rejected'}
                              onClick={() => handleDecideSuggestion(linkedSugg.id, 'rejected')}
                              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700 disabled:opacity-50"
                            >
                              <X className="w-3.5 h-3.5" />
                              {suggStatus === 'rejected' ? 'Rejected' : 'Reject'}
                            </button>
                          </>
                        ) : isMissingCat ? (
                          <>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => {
                                setEditingSuggestionId(linkedSugg.id);
                                setEditDraft(linkedSugg.edited_text ?? '');
                              }}
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' && activeAction === 'fill_missing_text'
                                  ? 'bg-sky-700 text-white'
                                  : 'bg-emerald-600 hover:bg-emerald-700 text-white'
                              } disabled:opacity-50`}
                            >
                              <Edit3 className="w-3.5 h-3.5" />
                              Fill Missing Text
                            </button>

                            <button
                              type="button"
                              disabled={
                                isBusy ||
                                (suggStatus === 'approved' && activeAction === 'delete_row')
                              }
                              onClick={() => requestDeleteRowConfirm(issue, linkedSugg)}
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' && activeAction === 'delete_row'
                                  ? 'bg-rose-700 text-white opacity-80 cursor-default'
                                  : 'border border-rose-300 bg-rose-50 hover:bg-rose-100 text-rose-700'
                              } disabled:opacity-50`}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                              {suggStatus === 'approved' && activeAction === 'delete_row'
                                ? 'Delete Row Approved'
                                : 'Delete Row'}
                            </button>

                            <button
                              type="button"
                              disabled={isBusy || suggStatus === 'rejected'}
                              onClick={() => handleDecideSuggestion(linkedSugg.id, 'rejected')}
                              className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'rejected'
                                  ? 'border-rose-300 bg-rose-100 text-rose-800 opacity-75 cursor-default'
                                  : 'border-rose-200 bg-white hover:bg-rose-50 text-rose-700'
                              } disabled:opacity-50`}
                            >
                              <X className="w-3.5 h-3.5" />
                              {suggStatus === 'rejected' ? 'Rejected' : 'Reject'}
                            </button>
                          </>
                        ) : isCrossRowDup ? (
                          <>
                            <button
                              type="button"
                              disabled={
                                isBusy ||
                                (suggStatus === 'approved' &&
                                  activeAction === 'keep_original_delete_copy')
                              }
                              onClick={() =>
                                handleDecideSuggestion(linkedSugg.id, 'approved', {
                                  selectedAction: 'keep_original_delete_copy',
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' &&
                                activeAction === 'keep_original_delete_copy'
                                  ? 'bg-sky-700 text-white opacity-85 cursor-default'
                                  : isExactDup
                                  ? 'bg-emerald-600 hover:bg-emerald-700 text-white'
                                  : 'border border-sky-200 bg-[#F4FAFF] hover:bg-[#EAF6FF] text-[#101828]'
                              } disabled:opacity-50`}
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                              Keep Original &amp; Delete Copy
                            </button>

                            <button
                              type="button"
                              disabled={
                                isBusy ||
                                (suggStatus === 'approved' && activeAction === 'keep_both')
                              }
                              onClick={() =>
                                handleDecideSuggestion(linkedSugg.id, 'approved', {
                                  selectedAction: 'keep_both',
                                })
                              }
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' && activeAction === 'keep_both'
                                  ? 'bg-sky-700 text-white opacity-85 cursor-default'
                                  : isSemantic
                                  ? 'border-2 border-emerald-500 bg-emerald-50 hover:bg-emerald-100 text-emerald-900'
                                  : 'border border-sky-200 bg-white hover:bg-[#EAF6FF] text-[#101828]'
                              } disabled:opacity-50`}
                            >
                              <Check className="w-3.5 h-3.5" />
                              Keep Both{isSemantic ? ' (Safe Default)' : ''}
                            </button>

                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                setKeepOneState({
                                  suggestion: linkedSugg,
                                  occurrences: [
                                    {
                                      record_id: issue.matched_record_id || 'Anchor',
                                      row_number: anchorRow || null,
                                      preview: issue.matched_text || '',
                                      is_first: true,
                                    },
                                    {
                                      record_id: issue.record_id,
                                      row_number: issue.row_number || null,
                                      preview: issue.original_text || '',
                                      is_first: false,
                                    },
                                  ],
                                })
                              }
                              className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-indigo-50 hover:bg-indigo-100 px-3 py-1.5 text-xs font-semibold text-indigo-800 disabled:opacity-50"
                            >
                              Keep One
                            </button>

                            <button
                              type="button"
                              disabled={
                                isBusy ||
                                (suggStatus === 'approved' && activeAction === 'delete_both')
                              }
                              onClick={() => requestDeleteBothConfirm(issue, linkedSugg)}
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved' && activeAction === 'delete_both'
                                  ? 'bg-rose-700 text-white opacity-85 cursor-default'
                                  : 'border border-rose-300 bg-rose-50 hover:bg-rose-100 text-rose-700'
                              } disabled:opacity-50`}
                            >
                              <AlertTriangle className="w-3.5 h-3.5" />
                              Delete Both
                            </button>
                          </>
                        ) : (
                          <>
                            <button
                              type="button"
                              disabled={isBusy || suggStatus === 'approved'}
                              onClick={() => handleDecideSuggestion(linkedSugg.id, 'approved')}
                              className={`inline-flex items-center gap-1 rounded-lg px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'approved'
                                  ? 'bg-sky-700 text-white opacity-75 cursor-default'
                                  : 'bg-emerald-600 hover:bg-emerald-700 text-white'
                              } disabled:opacity-50`}
                            >
                              <Check className="w-3.5 h-3.5" />
                              {suggStatus === 'approved' ? 'Approved' : 'Approve'}
                            </button>

                            <button
                              type="button"
                              disabled={isBusy || suggStatus === 'rejected'}
                              onClick={() => handleDecideSuggestion(linkedSugg.id, 'rejected')}
                              className={`inline-flex items-center gap-1 rounded-lg border px-3 py-1.5 text-xs font-semibold transition ${
                                suggStatus === 'rejected'
                                  ? 'border-rose-300 bg-rose-100 text-rose-800 opacity-75 cursor-default'
                                  : 'border-rose-200 bg-rose-50 hover:bg-rose-100 text-rose-700'
                              } disabled:opacity-50`}
                            >
                              <X className="w-3.5 h-3.5" />
                              {suggStatus === 'rejected' ? 'Rejected' : 'Reject'}
                            </button>

                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => {
                                setEditingSuggestionId(linkedSugg.id);
                                setEditDraft(
                                  linkedSugg.edited_text ??
                                    linkedSugg.suggested_text ??
                                    issue.original_text ??
                                    ''
                                );
                              }}
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                            >
                              <Edit3 className="w-3.5 h-3.5 text-sky-600" />
                              Edit Suggestion
                            </button>
                          </>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}

        {/* Pagination */}
        {totalFiltered > 0 && (
          <div className="flex items-center justify-between gap-4 pt-2 text-xs text-ink-muted">
            <span>
              Showing page <strong className="text-[#101828]">{page}</strong> of{' '}
              <strong className="text-[#101828]">{totalPages}</strong> ({totalFiltered} issue(s))
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] disabled:opacity-40 font-semibold text-[#101828]"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
                Prev
              </button>
              <button
                type="button"
                disabled={page >= totalPages}
                onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                className="inline-flex items-center gap-1 px-3 py-1.5 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] disabled:opacity-40 font-semibold text-[#101828]"
              >
                Next
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
        )}

        {/* Issue & Linked Correction Detail Modal */}
        {(selectedIssue || loadingDetail) && (
          <div className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="w-full max-w-2xl rounded-2xl border border-sky-200 bg-white p-6 space-y-4 shadow-2xl max-h-[85vh] overflow-y-auto">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-bold text-[#101828]">Issue &amp; Correction Details</h3>
                <button
                  type="button"
                  onClick={() => setSelectedIssue(null)}
                  className="p-1.5 rounded-lg hover:bg-[#EAF6FF] text-slate-500"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              {loadingDetail ? (
                <div className="py-8 flex items-center justify-center gap-2 text-ink-muted text-sm">
                  <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
                  Loading details...
                </div>
              ) : (
                selectedIssue && (
                  <div className="space-y-3 text-xs">
                    <div className="grid grid-cols-2 gap-3 text-[#101828]">
                      <div>
                        <span className="text-ink-subtle">Agent:</span> {selectedIssue.agent_name}
                      </div>
                      <div>
                        <span className="text-ink-subtle">Category:</span>{' '}
                        {selectedIssue.issue_category}
                      </div>
                      <div>
                        <span className="text-ink-subtle">Type:</span> {selectedIssue.issue_type}
                      </div>
                      <div>
                        <span className="text-ink-subtle">Severity:</span> {selectedIssue.severity}
                      </div>
                      <div>
                        <span className="text-ink-subtle">Record ID:</span> {selectedIssue.record_id}
                      </div>
                      <div>
                        <span className="text-ink-subtle">Row #:</span>{' '}
                        {selectedIssue.row_number ?? 'N/A'}
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#F7FBFF] p-3 border border-sky-100">
                      <p className="text-ink-subtle mb-1 font-semibold">Detection Explanation</p>
                      <p className="text-[#101828]">{selectedIssue.explanation}</p>
                    </div>

                    {selectedLinkedSuggestion && (
                      <div className="rounded-xl bg-emerald-50/70 p-3 border border-emerald-200 space-y-1.5">
                        <p className="text-emerald-900 font-semibold">
                          Linked Suggestion #{selectedLinkedSuggestion.id} (
                          {selectedLinkedSuggestion.status.toUpperCase()} &bull;{' '}
                          {Math.round((selectedLinkedSuggestion.confidence ?? 0) * 100)}%
                          confidence)
                        </p>
                        <p className="text-emerald-950">{selectedLinkedSuggestion.reasoning}</p>
                        {selectedLinkedSuggestion.evidence && (
                          <pre className="text-[11px] text-emerald-900 overflow-x-auto bg-white/80 rounded-lg p-2 border border-emerald-100">
                            {JSON.stringify(selectedLinkedSuggestion.evidence, null, 2)}
                          </pre>
                        )}
                      </div>
                    )}

                    <div className="rounded-xl bg-[#F7FBFF] p-3 border border-sky-100">
                      <p className="text-ink-subtle mb-1 font-semibold">Structured Issue Metadata</p>
                      <pre className="text-[11px] text-sky-900 overflow-x-auto">
                        {JSON.stringify(selectedIssue.details || {}, null, 2)}
                      </pre>
                    </div>
                  </div>
                )
              )}
            </div>
          </div>
        )}

        {/* Correction History & Undo Modal (accessible from toolbar button) */}
        {historyOpen && (
          <div className="fixed inset-0 z-50 bg-slate-900/40 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="w-full max-w-2xl rounded-2xl border border-sky-200 bg-white p-6 space-y-4 shadow-2xl max-h-[85vh] overflow-y-auto">
              <div className="flex items-center justify-between">
                <h3 className="text-base font-bold text-[#101828] flex items-center gap-2">
                  <History className="w-4 h-4 text-sky-600" />
                  Text Correction History &amp; Undo
                </h3>
                <button
                  type="button"
                  onClick={() => setHistoryOpen(false)}
                  className="p-1.5 rounded-lg hover:bg-[#EAF6FF] text-slate-500"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {historyBatches.length === 0 && decisionLogs.length === 0 ? (
                <p className="text-xs text-ink-muted py-4">
                  No correction decisions or applied cleaned exports recorded yet.
                </p>
              ) : (
                <div className="space-y-4 text-xs">
                  {historyBatches.length > 0 && (
                    <div className="space-y-2">
                      <p className="font-semibold text-[#101828]">Cleaned Export Batches</p>
                      {historyBatches.map((batch) => (
                        <div
                          key={batch.export_id}
                          className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-3 flex flex-wrap items-center justify-between gap-2"
                        >
                          <div>
                            <p className="font-semibold text-[#101828]">
                              {batch.filename}{' '}
                              {batch.is_active ? (
                                <span className="ml-1 rounded bg-emerald-100 px-1.5 py-0.5 text-[10px] text-emerald-800">
                                  Active
                                </span>
                              ) : (
                                <span className="ml-1 rounded bg-slate-200 px-1.5 py-0.5 text-[10px] text-slate-700">
                                  Reverted / Superseded
                                </span>
                              )}
                            </p>
                            <p className="text-ink-subtle mt-0.5">
                              {batch.applied_count} applied &bull; {batch.total_records} records &bull;{' '}
                              {batch.quality_score_after !== undefined &&
                                batch.quality_score_after !== null && (
                                  <>
                                    DQS:{' '}
                                    <strong className="text-[#101828]">
                                      {Number(batch.quality_score_after).toFixed(1)}
                                    </strong>
                                    {batch.quality_delta !== undefined &&
                                      batch.quality_delta !== null && (
                                        <span>
                                          {' '}
                                          ({batch.quality_delta >= 0 ? `+${batch.quality_delta}` : batch.quality_delta})
                                        </span>
                                      )}{' '}
                                    &bull;{' '}
                                  </>
                                )}
                              {batch.created_at
                                ? new Date(batch.created_at).toLocaleString()
                                : 'Recent'}
                            </p>
                          </div>
                          <div className="flex items-center gap-2">
                            <button
                              type="button"
                              onClick={() =>
                                handleDownloadCleaned({
                                  id: batch.export_id,
                                  filename: batch.filename,
                                })
                              }
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white hover:bg-[#EAF6FF] px-2.5 py-1.5 font-semibold text-[#101828]"
                            >
                              <Download className="w-3.5 h-3.5 text-sky-600" />
                              Download
                            </button>
                            {batch.is_active && (
                              <button
                                type="button"
                                disabled={undoing}
                                onClick={() =>
                                  handleUndoCorrections({
                                    export_id: batch.export_id,
                                    target_status: 'pending',
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-lg border border-amber-300 bg-amber-50 hover:bg-amber-100 px-2.5 py-1.5 font-semibold text-amber-900 disabled:opacity-50"
                              >
                                <RotateCcw className="w-3.5 h-3.5" />
                                Undo Batch
                              </button>
                            )}
                          </div>
                        </div>
                      ))}
                    </div>
                  )}

                  {decisionLogs.length > 0 && (
                    <div className="space-y-2">
                      <p className="font-semibold text-[#101828]">Recent Audit Decisions</p>
                      <div className="space-y-1.5 max-h-60 overflow-y-auto pr-1">
                        {decisionLogs.slice(0, 30).map((log) => (
                          <div
                            key={log.id}
                            className="rounded-lg border border-sky-100 bg-white px-3 py-2 flex items-center justify-between gap-2"
                          >
                            <span className="text-[#101828]">
                              Suggestion #{log.suggestion_id}:{' '}
                              <strong className="uppercase text-sky-700">{log.decision}</strong>
                              {log.after_value ? ` → ${log.after_value}` : ''}
                              {log.notes ? ` (${log.notes})` : ''}
                            </span>
                            <span className="text-[11px] text-ink-subtle shrink-0">
                              {log.decided_at ? new Date(log.decided_at).toLocaleString() : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </div>
          </div>
        )}

        <KeepOneOccurrenceModal
          isOpen={Boolean(keepOneState)}
          occurrences={keepOneState?.occurrences || []}
          busy={Boolean(busySuggestionId)}
          onCancel={() => setKeepOneState(null)}
          onConfirm={(chosen) =>
            handleDecideSuggestion(keepOneState.suggestion.id, 'approved', {
              selectedAction: 'keep_one',
              retainedRecordId: chosen?.record_id,
              retainedRowNumber: chosen?.row_number,
              confirmDestructive: true,
            })
          }
        />

        {/* Destructive Action Confirmation Dialog */}
        {confirmModal && (
          <div className="fixed inset-0 z-50 bg-slate-900/50 backdrop-blur-sm flex items-center justify-center p-4">
            <div className="w-full max-w-md rounded-2xl border border-rose-200 bg-white p-6 space-y-4 shadow-2xl">
              <div className="flex items-start gap-3">
                <div className="rounded-xl bg-rose-100 p-2 text-rose-700 shrink-0">
                  <AlertTriangle className="w-5 h-5" />
                </div>
                <div className="space-y-1">
                  <h3 className="text-base font-bold text-[#101828]">{confirmModal.title}</h3>
                  <p className="text-xs text-ink-muted leading-relaxed">{confirmModal.description}</p>
                </div>
              </div>
              {confirmModal.affectedText && (
                <div className="rounded-xl border border-rose-100 bg-rose-50/70 p-3 text-xs text-rose-900">
                  {confirmModal.affectedText}
                </div>
              )}
              <div className="flex items-center justify-end gap-2 pt-2">
                <button
                  type="button"
                  onClick={() => setConfirmModal(null)}
                  className="rounded-xl border border-sky-200 bg-white hover:bg-slate-50 px-4 py-2 text-xs font-semibold text-[#101828]"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={applying || Boolean(busySuggestionId)}
                  onClick={confirmModal.onConfirm}
                  className="rounded-xl bg-rose-600 hover:bg-rose-700 px-4 py-2 text-xs font-semibold text-white shadow-sm disabled:opacity-50"
                >
                  {confirmModal.confirmLabel || 'Confirm'}
                </button>
              </div>
            </div>
          </div>
        )}
      </PageTransition>
    </DashboardLayout>
  );
}
