import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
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
  ImagePlus,
  Loader2,
  Play,
  RotateCcw,
  Search,
  ShieldAlert,
  Trash2,
  X,
  XCircle,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import AuthorizedImage from '../components/common/AuthorizedImage';
import ImageQualityEvaluationSection from '../components/analysis/ImageQualityEvaluationSection';
import KeepOneOccurrenceModal from '../components/analysis/KeepOneOccurrenceModal';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  applyImageCorrections,
  bulkDecideImageSuggestions,
  decideImageSuggestion,
  downloadCleanedImageDataset,
  getCleanedRecordImageUrl,
  getImageAnalysisResults,
  getImageAnalysisStatus,
  getImageCorrectionHistory,
  undoImageCorrections,
  uploadReplacementImage,
} from '../services/imageDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';

const BASE_TABS = [
  { id: 'missing_image', label: 'Missing & Corrupted', overviewKey: 'missing_image_count' },
  { id: 'duplicate_image', label: 'Duplicates & Similarity', overviewKey: 'duplicate_image_count' },
  { id: 'image_quality', label: 'Image Quality', overviewKey: 'image_quality_count' },
  { id: 'image_format', label: 'Format & Dimensions', overviewKey: 'image_format_count' },
  { id: 'image_label', label: 'Labels & Conflicts', overviewKey: 'image_label_count' },
];

const MULTIMODAL_TABS = [
  { id: 'text_metadata', label: 'Multimodal Text', overviewKey: 'text_metadata_count' },
  { id: 'tabular_metadata', label: 'Structured Metadata', overviewKey: 'tabular_metadata_count' },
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

export default function ImageAnalysisDashboardPage() {
  const { runId } = useParams();
  const toast = useToast();
  const replaceInputRef = useRef(null);

  const [runStatus, setRunStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingIssues, setLoadingIssues] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [busySuggestionId, setBusySuggestionId] = useState(null);
  const [replaceTargetSuggId, setReplaceTargetSuggId] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [error, setError] = useState('');

  const [activeTab, setActiveTab] = useState('missing_image');
  const [severityFilter, setSeverityFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);

  const [editingSuggestionId, setEditingSuggestionId] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [editActionMode, setEditActionMode] = useState(null);
  const [selectedMethods, setSelectedMethods] = useState({});
  const [confirmModal, setConfirmModal] = useState(null);
  const [detailModal, setDetailModal] = useState(null);
  const [keepOneModal, setKeepOneModal] = useState(null);

  const fetchResults = useCallback(
    async (targetPage = page, { silent = false } = {}) => {
      try {
        if (!silent) setLoadingIssues(true);
        const params = { page: targetPage, page_size: 15, category: activeTab };
        if (severityFilter) params.severity = severityFilter;
        if (statusFilter) params.correction_status = statusFilter;
        if (searchQuery) params.search = searchQuery;

        const data = await getImageAnalysisResults(runId, params);
        setResults(data);
        setRunStatus(data.run);
      } catch (err) {
        setError(extractApiError(err, 'Failed to load image analysis results.'));
      } finally {
        setLoadingIssues(false);
        setLoading(false);
      }
    },
    [runId, activeTab, severityFilter, statusFilter, searchQuery, page]
  );

  const loadHistory = useCallback(async () => {
    try {
      const h = await getImageCorrectionHistory(runId);
      setHistoryData(h);
    } catch {
      // ignore non-critical prefetch
    }
  }, [runId]);

  useEffect(() => {
    let active = true;
    let timer = null;

    const poll = async () => {
      try {
        const st = await getImageAnalysisStatus(runId);
        if (!active) return;
        setRunStatus(st);
        if (st.status === 'pending' || st.status === 'running') {
          setLoading(false);
          timer = setTimeout(poll, 1200);
        } else if (st.status === 'completed') {
          await Promise.all([fetchResults(1), loadHistory()]);
        } else {
          setLoading(false);
        }
      } catch (err) {
        if (active) {
          setError(extractApiError(err, 'Failed to fetch image analysis status.'));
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
  }, [activeTab, severityFilter, statusFilter, searchQuery, page]); // eslint-disable-line react-hooks/exhaustive-deps

  const suggestions = useMemo(() => results?.suggestions || [], [results?.suggestions]);
  const isMultimodal = results?.dataset?.dataset_mode === 'multimodal' || runStatus?.dataset_mode === 'multimodal';
  const tabs = useMemo(
    () => (isMultimodal ? [...BASE_TABS, ...MULTIMODAL_TABS] : BASE_TABS),
    [isMultimodal]
  );

  const suggestionByIssueId = useMemo(() => {
    const map = new Map();
    for (const s of suggestions) {
      if (s.issue_id !== null && s.issue_id !== undefined) {
        map.set(s.issue_id, s);
      }
    }
    return map;
  }, [suggestions]);

  const categoryActionableCounts = useMemo(() => {
    const map = {};
    for (const t of tabs) map[t.id] = 0;
    for (const s of suggestions) {
      if (s.status === 'pending' || s.status === 'approved') {
        map[s.issue_category] = (map[s.issue_category] || 0) + 1;
      }
    }
    return map;
  }, [suggestions, tabs]);

  const safeCategoryPendingIds = useMemo(() => {
    return suggestions
      .filter(
        (s) =>
          s.issue_category === activeTab &&
          s.status === 'pending' &&
          !s.requires_manual_review &&
          !['near_image_duplicate', 'image_label_conflict'].includes(s.issue_type) &&
          !['replace_image', 'edit_url', 'replace_url'].includes(s.recommended_action) &&
          (s.confidence ?? 0) >= 0.85
      )
      .map((s) => s.id);
  }, [suggestions, activeTab]);

  const handleDecide = async (
    suggestionId,
    decision,
    {
      selectedAction = null,
      editedValue = null,
      confirmDestructive = false,
      retainedRecordId = null,
      retainedRowNumber = null,
    } = {}
  ) => {
    if (busySuggestionId === suggestionId) return;
    try {
      setBusySuggestionId(suggestionId);
      const payload = {
        decision,
        selected_action: selectedAction,
        edited_value: editedValue,
        confirm_destructive: confirmDestructive,
      };
      if (retainedRecordId !== null && retainedRecordId !== undefined) {
        payload.retained_record_id = retainedRecordId;
      }
      if (retainedRowNumber !== null && retainedRowNumber !== undefined) {
        payload.retained_row_number = retainedRowNumber;
      }
      const res = await decideImageSuggestion(suggestionId, payload);
      toast.success(res.message || `Suggestion ${decision}.`, 'Decision Saved');
      setEditingSuggestionId(null);
      setEditDraft('');
      setEditActionMode(null);
      setConfirmModal(null);
      setKeepOneModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update decision.'));
    } finally {
      setBusySuggestionId(null);
    }
  };

  const handleTriggerReplace = (suggestionId) => {
    setReplaceTargetSuggId(suggestionId);
    if (replaceInputRef.current) {
      replaceInputRef.current.value = '';
      replaceInputRef.current.click();
    }
  };

  const handleReplacementFilePicked = async (e) => {
    const file = e.target.files?.[0];
    const targetId = replaceTargetSuggId;
    if (!file || !targetId) return;
    try {
      setBusySuggestionId(targetId);
      const res = await uploadReplacementImage(targetId, file);
      toast.success(res.message || 'Replacement image uploaded & approved.', 'Replacement Staged');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to upload replacement image.'));
    } finally {
      setBusySuggestionId(null);
      setReplaceTargetSuggId(null);
    }
  };

  const handleBulkApproveSafe = async () => {
    if (safeCategoryPendingIds.length === 0) return;
    try {
      const res = await bulkDecideImageSuggestions(runId, {
        suggestion_ids: safeCategoryPendingIds,
        decision: 'approved',
      });
      toast.success(res.message || 'Safe fixes approved.', 'Bulk Decision Saved');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Bulk approval failed.'));
    }
  };

  const executeApply = async () => {
    if (applying) return;
    try {
      setApplying(true);
      setError('');
      const res = await applyImageCorrections(runId);
      toast.success(res.message, 'Cleaned Export Generated');
      setConfirmModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      const msg = extractApiError(err, 'Failed to apply approved corrections.');
      setError(msg);
      toast.error(msg);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } finally {
      setApplying(false);
    }
  };

  const handleApply = () => {
    const approvedCount = (results?.suggestion_counts?.approved ?? 0);
    if (approvedCount === 0 || applying) return;
    const destructiveCount = suggestions.filter(
      (s) => s.status === 'approved' && ['remove_row', 'keep_original_delete_copy', 'delete_both'].includes(s.recommended_action)
    ).length;

    if (destructiveCount > 0) {
      setConfirmModal({
        title: 'Confirm Applying Image Corrections & Removals',
        description: `Apply ${approvedCount} approved correction(s) (including ${destructiveCount} record/image removal(s)) to a new cleaned ZIP export? Original uploaded files remain untouched.`,
        confirmLabel: `Apply ${approvedCount} Correction(s)`,
        onConfirm: executeApply,
      });
      return;
    }
    executeApply();
  };

  const handleUndo = async (payload) => {
    if (undoing) return;
    try {
      setUndoing(true);
      const res = await undoImageCorrections(runId, payload);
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
      await downloadCleanedImageDataset(runId, exp.filename, exp.id);
      toast.success(`Downloaded "${exp.filename}".`, 'Download Complete');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download cleaned ZIP export.'));
    }
  };

  if (loading && !runStatus) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading image quality analysis...</span>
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
                  Running {runStatus.dataset_mode === 'multimodal' ? 'Multimodal' : 'Image'} Quality Detection Pipeline
                </h1>
                <p className="text-xs text-ink-muted mt-0.5">
                  Current Stage: <span className="text-sky-700 font-semibold">{runStatus.current_stage}</span>
                </p>
              </div>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-2">
              {agentEntries.map(([name, state]) => (
                <div key={name} className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-1.5">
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
                    Status: <span className="capitalize font-medium text-[#101828]">{state.status}</span>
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
          <Link to="/datasets" className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700">
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Datasets
          </Link>
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 space-y-2">
            <h2 className="text-lg font-semibold text-rose-800 flex items-center gap-2">
              <XCircle className="w-5 h-5" />
              Image Analysis Run Failed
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
  const suggestionCounts = results?.suggestion_counts || { pending: 0, approved: 0, rejected: 0, applied: 0 };
  const cleanedExports = results?.cleaned_exports || [];
  const activeExport = cleanedExports[0] || null;
  const historyBatches = historyData?.history_batches || [];
  const decisionLogs = historyData?.decision_logs || [];
  const totalPages = results?.total_pages || 1;
  const hasSuggestions = suggestions.length > 0;

  const overviewCards = [
    { label: 'Records / Images', value: `${overview.total_records ?? 0} / ${overview.readable_images ?? 0}` },
    { label: 'Issues Detected', value: overview.total_issues ?? 0, accent: 'text-sky-700' },
    { label: 'Missing / Corrupt', value: overview.missing_image_count ?? 0 },
    { label: 'Exact Duplicates', value: overview.exact_duplicate_count ?? 0 },
    { label: 'Near (pHash)', value: overview.near_duplicate_count ?? 0 },
    { label: 'Quality Defects', value: overview.image_quality_count ?? 0 },
    { label: 'Format / Size', value: overview.image_format_count ?? 0 },
    {
      label: 'Labels / Conflicts',
      value: (overview.image_label_count ?? 0) + (overview.image_label_conflict_count ?? 0),
    },
  ];

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <input
          ref={replaceInputRef}
          type="file"
          accept=".jpg,.jpeg,.png,.webp,.bmp,.tiff,.tif,.gif"
          onChange={handleReplacementFilePicked}
          className="hidden"
        />

        {/* Header + Inline Apply / Download / History */}
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <div>
            <Link
              to={dataset ? `/image-datasets/${dataset.id}` : '/datasets'}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800 mb-1.5"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Dataset Preview
            </Link>
            <h1 className="text-2xl font-bold text-[#101828]">
              {isMultimodal ? 'Multimodal' : 'Image'} Quality Detection &amp; Inline Correction
            </h1>
            <p className="text-xs text-ink-muted mt-1">
              Dataset: <strong className="text-[#101828]">{dataset?.filename || `#${runId}`}</strong> &bull; Original files strictly preserved
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={handleApply}
              disabled={applying || (suggestionCounts.approved ?? 0) === 0}
              className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 hover:bg-emerald-700 disabled:opacity-45 px-4 py-2 text-xs font-semibold text-white shadow-sm transition"
            >
              {applying ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Play className="w-3.5 h-3.5" />}
              Apply Corrections ({suggestionCounts.approved ?? 0})
            </button>

            {activeExport && (
              <button
                type="button"
                onClick={() => handleDownloadCleaned(activeExport)}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] hover:bg-[#1D2939] px-4 py-2 text-xs font-semibold text-white shadow-sm transition"
              >
                <Download className="w-3.5 h-3.5" />
                Download Cleaned ZIP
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
              {historyBatches.length > 0 && (
                <span className="ml-0.5 rounded-full bg-sky-100 px-1.5 py-0.5 text-[10px] font-bold text-sky-800">
                  {historyBatches.length}
                </span>
              )}
            </button>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Overview Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-4 xl:grid-cols-8 gap-3">
          {overviewCards.map((c) => (
            <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-3.5 shadow-card">
              <p className="text-[11px] text-ink-subtle leading-tight">{c.label}</p>
              <p className={`text-xl font-bold mt-1.5 ${c.accent || 'text-[#101828]'}`}>{c.value}</p>
            </div>
          ))}
        </div>

        {/* Before & After Score Comparison */}
        <ImageQualityEvaluationSection qualityEvaluation={results?.quality_evaluation} />

        {/* Category Tabs + Counts */}
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-3">
          <div className="flex items-center gap-2 overflow-x-auto pb-1">
            {tabs.map((tab) => {
              const detected = overview[tab.overviewKey] ?? 0;
              const badge = hasSuggestions ? categoryActionableCounts[tab.id] ?? 0 : detected;
              const active = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  type="button"
                  onClick={() => {
                    setActiveTab(tab.id);
                    setPage(1);
                  }}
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
                    {badge}
                  </span>
                </button>
              );
            })}
          </div>

          <div className="flex flex-wrap items-center gap-2 text-[11px] font-semibold">
            <span className="rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 text-amber-800">
              Pending: {suggestionCounts.pending ?? 0}
            </span>
            <span className="rounded-lg border border-sky-200 bg-sky-50 px-2.5 py-1 text-sky-800">
              Approved: {suggestionCounts.approved ?? 0}
            </span>
            <span className="rounded-lg border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-emerald-800">
              Applied: {suggestionCounts.applied ?? 0}
            </span>
            <span className="rounded-lg border border-rose-200 bg-rose-50 px-2.5 py-1 text-rose-700">
              Rejected: {suggestionCounts.rejected ?? 0}
            </span>
          </div>
        </div>

        {/* Filter & Safe Bulk Bar */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap items-center gap-2.5">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-sky-500 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={searchInput}
                onChange={(e) => setSearchInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === 'Enter') {
                    setSearchQuery(searchInput);
                    setPage(1);
                  }
                }}
                placeholder="Search image path, record..."
                className="h-9 pl-8 pr-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs text-[#101828]"
              />
            </div>

            <select
              value={severityFilter}
              onChange={(e) => {
                setSeverityFilter(e.target.value);
                setPage(1);
              }}
              className="h-9 px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs text-[#101828]"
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
              className="h-9 px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-xs text-[#101828]"
            >
              <option value="">All Statuses</option>
              <option value="actionable">Actionable Only</option>
              <option value="pending">Pending</option>
              <option value="approved">Approved</option>
              <option value="applied">Applied</option>
              <option value="rejected">Rejected</option>
            </select>
          </div>

          {safeCategoryPendingIds.length > 0 && (
            <button
              type="button"
              onClick={handleBulkApproveSafe}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#EAF6FF] hover:bg-sky-100 px-3.5 py-2 text-xs font-semibold text-sky-900"
            >
              <CheckCheck className="w-3.5 h-3.5 text-sky-700" />
              Bulk Approve Safe ({safeCategoryPendingIds.length})
            </button>
          )}
        </div>

        {/* Issues & Inline Review Cards */}
        <div className="space-y-4">
          {loadingIssues ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 flex items-center justify-center gap-2 text-xs text-ink-muted">
              <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
              <span>Loading issues...</span>
            </div>
          ) : issues.length === 0 ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 text-center text-xs text-ink-muted">
              No issues found in this category with the active filters.
            </div>
          ) : (
            issues.map((iss) => {
              const sugg = suggestionByIssueId.get(iss.id);
              const isEditing = sugg && editingSuggestionId === sugg.id;
              const isBusy = sugg && busySuggestionId === sugg.id;
              const isApplied = sugg?.status === 'applied';
              const isManualDup = ['near_image_duplicate', 'exact_image_duplicate'].includes(iss.issue_type);
              const isUrlRecord = Boolean(
                iss.details?.is_url_record || sugg?.evidence?.reference_values?.is_url_record
              );
              const procResult = sugg?.evidence?.processing_result || null;
              const cleanedImgPreviewUrl =
                procResult?.cleaned_image_url ||
                (isApplied && activeExport && iss.record_id
                  ? getCleanedRecordImageUrl(runId, iss.record_id, activeExport.id)
                  : null);
              const origDims =
                procResult?.before_dimensions ||
                iss.details?.observed_dimensions ||
                (iss.details?.width && iss.details?.height
                  ? `${iss.details.width}x${iss.details.height}`
                  : null);
              const afterDims = procResult?.after_dimensions || null;
              const procStatus =
                procResult?.processing_status || (isApplied ? 'applied' : sugg?.status || 'pending');
              const supportsCropToggle = Boolean(
                sugg &&
                  ['normalize_dimensions', 'normalize_dimensions_crop'].includes(sugg.recommended_action)
              );

              const beforeMetrics = procResult?.before_metrics || iss.details || {};
              const afterMetrics = procResult?.after_metrics || null;
              const availableMethods = Array.isArray(sugg?.evidence?.available_methods)
                ? sugg.evidence.available_methods
                : [];
              const chosenMethod =
                selectedMethods[sugg?.id] || sugg?.edited_value || sugg?.suggested_value || '';
              const altEnhanceActions = (sugg?.evidence?.available_actions || []).filter(
                (a) =>
                  a.key !== sugg?.recommended_action &&
                  ![
                    'replace_image',
                    'replace_url',
                    'edit_url',
                    'remove_row',
                    'reject',
                    'normalize_dimensions_crop',
                    'normalize_dimensions',
                  ].includes(a.key)
              );

              return (
                <div
                  key={iss.id}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-4"
                >
                  <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                    <div className="flex items-start gap-4 min-w-0">
                      <div className="flex flex-col items-center gap-1 shrink-0">
                        <div className="h-16 w-16 rounded-xl overflow-hidden border border-sky-100">
                          <AuthorizedImage src={iss.thumbnail_url} alt={iss.image_path || iss.record_id} />
                        </div>
                        {cleanedImgPreviewUrl && (
                          <span className="text-[9px] font-semibold uppercase tracking-wide text-ink-subtle">
                            Original
                          </span>
                        )}
                      </div>
                      {cleanedImgPreviewUrl && (
                        <div className="flex flex-col items-center gap-1 shrink-0">
                          <div className="h-16 w-16 rounded-xl overflow-hidden border border-emerald-300 ring-1 ring-emerald-200">
                            <AuthorizedImage
                              src={cleanedImgPreviewUrl}
                              alt={`Enhanced ${iss.image_path || iss.record_id}`}
                            />
                          </div>
                          <span className="text-[9px] font-semibold uppercase tracking-wide text-emerald-700">
                            Enhanced
                          </span>
                        </div>
                      )}
                      {iss.matched_thumbnail_url && (
                        <div className="h-16 w-16 shrink-0 rounded-xl overflow-hidden border border-indigo-200 relative">
                          <AuthorizedImage src={iss.matched_thumbnail_url} alt={iss.matched_image_path || 'Matched'} />
                          <span className="absolute bottom-0 inset-x-0 bg-indigo-900/80 text-white text-[9px] text-center py-0.5">
                            Match
                          </span>
                        </div>
                      )}
                      <div className="min-w-0 space-y-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${SEVERITY_BADGE[iss.severity] || SEVERITY_BADGE.medium}`}>
                            {iss.severity}
                          </span>
                          <span className="rounded-md bg-[#F5FAFF] px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
                            {iss.issue_type}
                          </span>
                          <span className="text-xs font-mono text-ink-subtle">
                            {iss.record_id} {iss.row_number ? `(Row ${iss.row_number})` : ''}
                          </span>
                          {sugg && (
                            <span className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${STATUS_BADGE[sugg.status] || STATUS_BADGE.pending}`}>
                              {sugg.status}
                            </span>
                          )}
                          {sugg?.requires_manual_review && (
                            <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                              Manual Review Required
                            </span>
                          )}
                        </div>
                        <p className="text-sm font-semibold text-[#101828] break-all">
                          {iss.image_path || iss.observed_value || iss.record_id}
                        </p>
                        <p className="text-xs text-ink-muted">{iss.explanation}</p>
                        {(iss.details?.hashes?.length > 0 || iss.details?.image_paths?.length > 0) && (
                          <div className="mt-1.5 rounded-lg border border-sky-100 bg-[#F8FCFF] px-3 py-2 text-[11px] space-y-1">
                            <div className="flex flex-wrap items-center gap-3 font-semibold text-[#101828]">
                              {iss.similarity_score !== null && iss.similarity_score !== undefined && (
                                <span>Similarity: {Math.round(iss.similarity_score * 100)}%</span>
                              )}
                              {iss.details?.hamming_distance !== undefined && (
                                <span>pHash Distance: {iss.details.hamming_distance}/64</span>
                              )}
                              {iss.details?.sha256_hash && (
                                <span className="font-mono text-ink-subtle">
                                  SHA-256: {iss.details.sha256_hash.slice(0, 16)}...
                                </span>
                              )}
                            </div>
                            {Array.isArray(iss.details?.hashes) && iss.details.hashes.length > 0 && (
                              <div className="flex flex-wrap gap-x-3 gap-y-0.5 font-mono text-[10px] text-ink-muted">
                                {iss.details.hashes.map((entry, idx) => (
                                  <span key={entry.record_id || idx}>
                                    {entry.image_path}
                                    {entry.phash ? ` [pHash:${entry.phash.slice(0, 8)}]` : ''}
                                  </span>
                                ))}
                              </div>
                            )}
                          </div>
                        )}
                        {sugg?.replacement_filename && (
                          <p className="text-xs font-semibold text-emerald-700">
                            Staged Replacement: {sugg.replacement_filename}
                          </p>
                        )}
                        {sugg?.edited_value && (
                          <p className="text-xs font-semibold text-sky-700">
                            Edited Value: {sugg.edited_value}
                          </p>
                        )}
                        {sugg && (origDims || afterDims || procResult?.correction_method || sugg.recommended_action) && (
                          <div className="mt-1.5 flex flex-wrap items-center gap-2 text-[11px]">
                            {sugg.recommended_action && (
                              <span className="rounded-md bg-sky-50 border border-sky-200 px-2 py-0.5 font-semibold text-sky-900">
                                Strategy: {procResult?.correction_method || sugg.edited_value || sugg.suggested_value || sugg.recommended_action}
                              </span>
                            )}
                            {origDims && (
                              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-slate-700">
                                {afterDims ? `Resolution: ${origDims} → ${afterDims}` : `Resolution: ${origDims}`}
                              </span>
                            )}
                            {(beforeMetrics?.blur_score != null || afterMetrics?.blur_score != null) && (
                              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-slate-700">
                                Sharpness: {beforeMetrics?.blur_score ?? '—'}
                                {afterMetrics?.blur_score != null ? ` → ${afterMetrics.blur_score}` : ''}
                              </span>
                            )}
                            {(beforeMetrics?.noise_level != null || afterMetrics?.noise_level != null) && (
                              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-slate-700">
                                Noise: {beforeMetrics?.noise_level ?? '—'}
                                {afterMetrics?.noise_level != null ? ` → ${afterMetrics.noise_level}` : ''}
                              </span>
                            )}
                            {(beforeMetrics?.contrast_std != null || afterMetrics?.contrast_std != null) && (
                              <span className="rounded-md bg-slate-100 px-2 py-0.5 font-mono text-slate-700">
                                Contrast: {beforeMetrics?.contrast_std ?? '—'}
                                {afterMetrics?.contrast_std != null ? ` → ${afterMetrics.contrast_std}` : ''}
                              </span>
                            )}
                            <span
                              className={`rounded-md px-2 py-0.5 font-semibold capitalize ${
                                procStatus === 'applied'
                                  ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                                  : procStatus === 'failed'
                                  ? 'bg-rose-50 text-rose-700 border border-rose-200'
                                  : 'bg-slate-50 text-slate-600 border border-slate-200'
                              }`}
                            >
                              Processing: {procStatus}
                            </span>
                          </div>
                        )}
                        {sugg && !isApplied && availableMethods.length > 1 && (
                          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
                            <label
                              htmlFor={`method-select-${sugg.id}`}
                              className="text-[11px] font-semibold text-ink-subtle"
                            >
                              Enhancement Method:
                            </label>
                            <select
                              id={`method-select-${sugg.id}`}
                              value={chosenMethod}
                              onChange={(e) =>
                                setSelectedMethods((prev) => ({
                                  ...prev,
                                  [sugg.id]: e.target.value,
                                }))
                              }
                              className="h-8 rounded-lg border border-sky-200 bg-[#F5FAFF] px-2.5 text-xs font-medium text-[#101828]"
                            >
                              {availableMethods.map((m) => (
                                <option key={m.key} value={m.key}>
                                  {m.label}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}
                        {procResult?.processing_error && (
                          <p className="text-xs font-semibold text-rose-700">
                            Processing Error: {procResult.processing_error}
                          </p>
                        )}
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => setDetailModal({ issue: iss, suggestion: sugg })}
                        className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                      >
                        <Eye className="w-3.5 h-3.5 text-sky-600" />
                        View Details
                      </button>

                      {sugg && !isApplied && (
                        <>
                          {(iss.issue_category === 'missing_image' || iss.issue_category === 'image_quality' || iss.issue_category === 'image_format') &&
                            !isUrlRecord && (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleTriggerReplace(sugg.id)}
                                className="inline-flex items-center gap-1 rounded-xl border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 px-3 py-1.5 text-xs font-semibold text-emerald-800"
                              >
                                <ImagePlus className="w-3.5 h-3.5" />
                                Replace Image
                              </button>
                            )}

                          {isUrlRecord &&
                            (iss.issue_category === 'missing_image' ||
                              iss.issue_category === 'image_quality' ||
                              iss.issue_type === 'unsupported_image_format') && (
                              <>
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => {
                                    setEditingSuggestionId(sugg.id);
                                    setEditActionMode('edit_url');
                                    setEditDraft(
                                      sugg.edited_value ?? iss.details?.source_url ?? iss.observed_value ?? ''
                                    );
                                  }}
                                  className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-900"
                                >
                                  <Edit3 className="w-3.5 h-3.5 text-sky-600" />
                                  Edit URL
                                </button>
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => {
                                    setEditingSuggestionId(sugg.id);
                                    setEditActionMode('replace_url');
                                    setEditDraft(sugg.edited_value ?? '');
                                  }}
                                  className="inline-flex items-center gap-1 rounded-xl border border-emerald-200 bg-emerald-50 hover:bg-emerald-100 px-3 py-1.5 text-xs font-semibold text-emerald-800"
                                >
                                  <ImagePlus className="w-3.5 h-3.5" />
                                  Replace URL
                                </button>
                              </>
                            )}

                          {isManualDup ? (
                            <>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDecide(sugg.id, 'approved', { selectedAction: 'keep_both' })}
                                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-900"
                              >
                                Keep Both
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => {
                                  const rawHashes = Array.isArray(iss.details?.hashes) ? iss.details.hashes : [];
                                  const occs =
                                    rawHashes.length >= 2
                                      ? rawHashes.map((entry, idx) => ({
                                          record_id: entry.record_id,
                                          row_number: entry.row_number ?? null,
                                          preview: entry.image_path || entry.record_id,
                                          is_first: idx === 0,
                                        }))
                                      : [
                                          {
                                            record_id: iss.matched_record_id || `${iss.record_id}_orig`,
                                            row_number: iss.details?.matched_row_number ?? null,
                                            preview:
                                              iss.matched_image_path || iss.matched_record_id || 'Original Image',
                                            is_first: true,
                                          },
                                          {
                                            record_id: iss.record_id,
                                            row_number: iss.row_number ?? null,
                                            preview: iss.image_path || iss.record_id || 'Duplicate Image',
                                            is_first: false,
                                          },
                                        ];
                                  setKeepOneModal({
                                    suggestionId: sugg.id,
                                    occurrences: occs,
                                  });
                                }}
                                className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-800"
                              >
                                Keep One
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDecide(sugg.id, 'approved', { selectedAction: 'keep_original_delete_copy' })}
                                className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900"
                              >
                                Keep Original &amp; Remove Copy
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  setConfirmModal({
                                    title: 'Confirm Remove Both Duplicate Images',
                                    description: `Both "${iss.matched_image_path || iss.matched_record_id}" and "${iss.image_path || iss.record_id}" will be removed from the cleaned export (originals remain untouched).`,
                                    confirmLabel: 'Confirm Remove Both',
                                    onConfirm: () =>
                                      handleDecide(sugg.id, 'approved', {
                                        selectedAction: 'delete_both',
                                        confirmDestructive: true,
                                      }),
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-rose-50 hover:bg-rose-100 px-3 py-1.5 text-xs font-semibold text-rose-700"
                              >
                                Remove Both
                              </button>
                            </>
                          ) : (
                            <>
                              <button
                                type="button"
                                disabled={
                                  isBusy ||
                                  (sugg.recommended_action === 'replace_image' && !sugg.replacement_stored_filename) ||
                                  (['edit_url', 'replace_url'].includes(sugg.recommended_action) && !sugg.edited_value)
                                }
                                onClick={() =>
                                  handleDecide(sugg.id, 'approved', {
                                    selectedAction: sugg.recommended_action,
                                    editedValue:
                                      availableMethods.length > 0 && chosenMethod ? chosenMethod : null,
                                  })
                                }
                                title={
                                  sugg.recommended_action === 'replace_image' && !sugg.replacement_stored_filename
                                    ? 'Upload a replacement image or choose Remove Row'
                                    : ['edit_url', 'replace_url'].includes(sugg.recommended_action) && !sugg.edited_value
                                    ? 'Enter a valid HTTP/HTTPS replacement URL or choose Remove Row'
                                    : 'Approve suggested action'
                                }
                                className="inline-flex items-center gap-1 rounded-xl bg-emerald-600 hover:bg-emerald-700 disabled:opacity-45 px-3 py-1.5 text-xs font-semibold text-white"
                              >
                                <Check className="w-3.5 h-3.5" />
                                Approve
                              </button>
                              {altEnhanceActions.map((alt) => (
                                <button
                                  key={alt.key}
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() =>
                                    handleDecide(sugg.id, 'approved', {
                                      selectedAction: alt.key,
                                    })
                                  }
                                  className="inline-flex items-center gap-1 rounded-xl border border-indigo-200 bg-indigo-50 hover:bg-indigo-100 px-3 py-1.5 text-xs font-semibold text-indigo-800"
                                >
                                  {alt.label}
                                </button>
                              ))}
                              {supportsCropToggle && (
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() =>
                                    handleDecide(sugg.id, 'approved', {
                                      selectedAction:
                                        sugg.recommended_action === 'normalize_dimensions_crop'
                                          ? 'normalize_dimensions'
                                          : 'normalize_dimensions_crop',
                                    })
                                  }
                                  className="inline-flex items-center gap-1 rounded-xl border border-indigo-200 bg-indigo-50 hover:bg-indigo-100 px-3 py-1.5 text-xs font-semibold text-indigo-800"
                                >
                                  {sugg.recommended_action === 'normalize_dimensions_crop'
                                    ? 'Approve (Pad)'
                                    : 'Approve (Center Crop)'}
                                </button>
                              )}
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDecide(sugg.id, 'approved', { selectedAction: 'remove_row' })}
                                className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                Remove Row
                              </button>
                              {!(
                                isUrlRecord &&
                                (iss.issue_category === 'missing_image' ||
                                  iss.issue_category === 'image_quality' ||
                                  iss.issue_type === 'unsupported_image_format')
                              ) && (
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => {
                                    setEditingSuggestionId(sugg.id);
                                    setEditActionMode(null);
                                    setEditDraft(sugg.edited_value ?? sugg.suggested_value ?? iss.observed_value ?? '');
                                  }}
                                  className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                                >
                                  <Edit3 className="w-3.5 h-3.5 text-sky-600" />
                                  Edit
                                </button>
                              )}
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => handleDecide(sugg.id, 'rejected')}
                                className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-white hover:bg-rose-50 px-3 py-1.5 text-xs font-semibold text-rose-700"
                              >
                                <X className="w-3.5 h-3.5" />
                                Reject
                              </button>
                            </>
                          )}
                        </>
                      )}

                      {sugg && isApplied && (
                        <button
                          type="button"
                          disabled={undoing}
                          onClick={() => handleUndo({ suggestion_id: sugg.id })}
                          className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-slate-50 hover:bg-slate-100 px-3 py-1.5 text-xs font-semibold text-slate-700"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                          Undo
                        </button>
                      )}
                    </div>
                  </div>

                  {isEditing && sugg && (
                    <div className="rounded-xl border border-sky-200 bg-[#F5FAFF] p-3.5 flex flex-wrap items-center gap-2.5">
                      <input
                        type="text"
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                        placeholder={
                          editActionMode === 'edit_url' || editActionMode === 'replace_url'
                            ? 'Enter valid https://... image URL'
                            : 'Enter replacement label, metadata, or format...'
                        }
                        className="h-9 flex-1 min-w-[200px] rounded-xl border border-sky-200 bg-white px-3 text-xs text-[#101828]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          handleDecide(sugg.id, 'approved', {
                            selectedAction:
                              editActionMode ||
                              (iss.issue_category === 'image_label'
                                ? 'edit_label'
                                : iss.issue_category === 'image_format'
                                ? sugg.recommended_action
                                : 'edit_metadata'),
                            editedValue: editDraft,
                          })
                        }
                        className="rounded-xl bg-[#101828] px-3.5 py-2 text-xs font-semibold text-white"
                      >
                        Save &amp; Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingSuggestionId(null);
                          setEditDraft('');
                          setEditActionMode(null);
                        }}
                        className="rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-ink-muted"
                      >
                        Cancel
                      </button>
                    </div>
                  )}
                </div>
              );
            })
          )}
        </div>

        {/* Pagination */}
        {totalPages > 1 && (
          <div className="flex items-center justify-center gap-3 pt-2 text-xs">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="rounded-xl border border-sky-200 bg-white px-3 py-2 font-semibold disabled:opacity-40"
            >
              <ChevronLeft className="h-4 w-4 inline" /> Previous
            </button>
            <span className="font-semibold text-[#101828]">
              Page {page} of {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="rounded-xl border border-sky-200 bg-white px-3 py-2 font-semibold disabled:opacity-40"
            >
              Next <ChevronRight className="h-4 w-4 inline" />
            </button>
          </div>
        )}
      </PageTransition>

      {/* Detail Modal */}
      {detailModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#101828]/50 p-4 backdrop-blur-[2px]">
          <div className="w-full max-w-2xl rounded-2xl border border-sky-200 bg-white p-6 shadow-elevated space-y-4 max-h-[90vh] overflow-y-auto">
            <div className="flex items-center justify-between border-b border-sky-100 pb-3">
              <h3 className="text-base font-bold text-[#101828]">
                Issue &amp; Correction Evidence ({detailModal.issue.issue_type})
              </h3>
              <button type="button" onClick={() => setDetailModal(null)} className="rounded-lg p-1 hover:bg-slate-100">
                <X className="h-4 w-4" />
              </button>
            </div>
            <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
              <div className="rounded-xl border border-sky-100 p-3 bg-[#F8FCFF]">
                <p className="text-[11px] font-bold text-ink-subtle mb-2">
                  Original Image
                  {detailModal.suggestion?.evidence?.processing_result?.before_dimensions
                    ? ` (${detailModal.suggestion.evidence.processing_result.before_dimensions})`
                    : ''}
                </p>
                <div className="h-40 rounded-lg overflow-hidden border border-sky-100">
                  <AuthorizedImage src={detailModal.issue.thumbnail_url} alt={detailModal.issue.record_id} className="h-full w-full object-contain bg-slate-50" />
                </div>
                <p className="mt-2 text-xs font-mono break-all">{detailModal.issue.image_path || detailModal.issue.record_id}</p>
              </div>
              {detailModal.suggestion?.evidence?.processing_result?.cleaned_image_url && (
                <div className="rounded-xl border border-emerald-200 p-3 bg-emerald-50/30">
                  <p className="text-[11px] font-bold text-emerald-800 mb-2">
                    Corrected Image
                    {detailModal.suggestion.evidence.processing_result.after_dimensions
                      ? ` (${detailModal.suggestion.evidence.processing_result.after_dimensions})`
                      : ''}
                  </p>
                  <div className="h-40 rounded-lg overflow-hidden border border-emerald-200">
                    <AuthorizedImage
                      src={detailModal.suggestion.evidence.processing_result.cleaned_image_url}
                      alt={`Cleaned ${detailModal.issue.record_id}`}
                      className="h-full w-full object-contain bg-slate-50"
                    />
                  </div>
                  <p className="mt-2 text-xs font-mono break-all">
                    {detailModal.suggestion.evidence.processing_result.cleaned_image_path || detailModal.issue.image_path}
                  </p>
                </div>
              )}
              {detailModal.issue.matched_thumbnail_url && (
                <div className="rounded-xl border border-indigo-100 p-3 bg-indigo-50/30">
                  <p className="text-[11px] font-bold text-indigo-700 mb-2">Matched Anchor Image</p>
                  <div className="h-40 rounded-lg overflow-hidden border border-indigo-100">
                    <AuthorizedImage src={detailModal.issue.matched_thumbnail_url} alt={detailModal.issue.matched_record_id || 'Match'} className="h-full w-full object-contain bg-slate-50" />
                  </div>
                  <p className="mt-2 text-xs font-mono break-all">{detailModal.issue.matched_image_path}</p>
                </div>
              )}
            </div>
            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-2 text-xs">
              <p><strong>Reason:</strong> {detailModal.issue.explanation}</p>
              {detailModal.suggestion && (
                <>
                  <p><strong>Suggested Action:</strong> {detailModal.suggestion.recommended_action}</p>
                  <p><strong>Expected Impact:</strong> {detailModal.suggestion.expected_impact}</p>
                  <p><strong>Confidence:</strong> {Math.round((detailModal.suggestion.confidence || 0) * 100)}%</p>
                  {detailModal.suggestion.evidence?.processing_result && (
                    <div className="mt-2 rounded-lg border border-emerald-200 bg-white p-3 space-y-1">
                      <p>
                        <strong>Processing Status:</strong>{' '}
                        <span className="capitalize">{detailModal.suggestion.evidence.processing_result.processing_status}</span>
                      </p>
                      <p>
                        <strong>Correction Method:</strong>{' '}
                        {detailModal.suggestion.evidence.processing_result.correction_method || detailModal.suggestion.recommended_action}
                      </p>
                      {(detailModal.suggestion.evidence.processing_result.before_dimensions ||
                        detailModal.suggestion.evidence.processing_result.after_dimensions) && (
                        <p>
                          <strong>Resolution:</strong>{' '}
                          {detailModal.suggestion.evidence.processing_result.before_dimensions || '—'} &rarr;{' '}
                          {detailModal.suggestion.evidence.processing_result.after_dimensions || '—'}
                        </p>
                      )}
                      {(detailModal.suggestion.evidence.processing_result.before_metrics ||
                        detailModal.suggestion.evidence.processing_result.after_metrics) && (
                        <div className="flex flex-wrap gap-3 font-mono text-[11px] pt-1">
                          <span>
                            Sharpness:{' '}
                            {detailModal.suggestion.evidence.processing_result.before_metrics?.blur_score ?? '—'} &rarr;{' '}
                            {detailModal.suggestion.evidence.processing_result.after_metrics?.blur_score ?? '—'}
                          </span>
                          <span>
                            Noise:{' '}
                            {detailModal.suggestion.evidence.processing_result.before_metrics?.noise_level ?? '—'} &rarr;{' '}
                            {detailModal.suggestion.evidence.processing_result.after_metrics?.noise_level ?? '—'}
                          </span>
                          <span>
                            Contrast:{' '}
                            {detailModal.suggestion.evidence.processing_result.before_metrics?.contrast_std ?? '—'} &rarr;{' '}
                            {detailModal.suggestion.evidence.processing_result.after_metrics?.contrast_std ?? '—'}
                          </span>
                        </div>
                      )}
                      {detailModal.suggestion.evidence.processing_result.processing_error && (
                        <p className="text-rose-700 font-semibold">
                          <strong>Error:</strong> {detailModal.suggestion.evidence.processing_result.processing_error}
                        </p>
                      )}
                    </div>
                  )}
                </>
              )}
              <pre className="mt-2 overflow-x-auto rounded-lg bg-white p-3 text-[11px] border border-sky-100">
                {JSON.stringify(detailModal.issue.details, null, 2)}
              </pre>
            </div>
          </div>
        </div>
      )}

      {/* Confirmation Modal */}
      {confirmModal && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#101828]/50 p-4 backdrop-blur-[2px]">
          <div className="w-full max-w-md rounded-2xl border border-sky-200 bg-white p-6 shadow-elevated space-y-4">
            <h3 className="text-base font-bold text-[#101828]">{confirmModal.title}</h3>
            <p className="text-xs text-ink-muted">{confirmModal.description}</p>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setConfirmModal(null)}
                className="rounded-xl border border-sky-200 px-4 py-2 text-xs font-semibold text-ink-muted"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={confirmModal.onConfirm}
                className="rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white"
              >
                {confirmModal.confirmLabel || 'Confirm'}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* History & Undo Drawer */}
      {historyOpen && (
        <div className="fixed inset-0 z-50 flex justify-end bg-[#101828]/40 backdrop-blur-[2px]">
          <div className="w-full max-w-lg bg-white h-full shadow-elevated border-l border-sky-200 p-6 overflow-y-auto space-y-5">
            <div className="flex items-center justify-between border-b border-sky-100 pb-3">
              <h3 className="text-base font-bold text-[#101828]">Correction History &amp; Undo</h3>
              <button type="button" onClick={() => setHistoryOpen(false)} className="rounded-lg p-1 hover:bg-slate-100">
                <X className="h-4 w-4" />
              </button>
            </div>

            <div className="space-y-3">
              <h4 className="text-xs font-bold uppercase text-ink-subtle">Applied Export Batches</h4>
              {historyBatches.length === 0 ? (
                <p className="text-xs text-ink-muted">No correction batches applied yet.</p>
              ) : (
                historyBatches.map((batch) => (
                  <div key={batch.export_id} className="rounded-xl border border-sky-100 bg-[#F8FCFF] p-3.5 text-xs space-y-1.5">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-bold text-[#101828]">{batch.filename}</span>
                      <span className={`rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${batch.status === 'undone' ? 'bg-slate-200 text-slate-700' : 'bg-emerald-50 text-emerald-700'}`}>
                        {batch.status}
                      </span>
                    </div>
                    <p className="text-ink-muted">
                      {batch.applied_count} correction(s) &bull; {batch.removed_count ?? 0} removed &bull; {batch.replaced_count ?? 0} replaced
                    </p>
                    {batch.status === 'applied' && (
                      <button
                        type="button"
                        disabled={undoing}
                        onClick={() => handleUndo({ export_id: batch.export_id })}
                        className="mt-1 inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1 text-[11px] font-semibold text-rose-700 hover:bg-rose-50"
                      >
                        <RotateCcw className="h-3 w-3" />
                        Undo Batch
                      </button>
                    )}
                  </div>
                ))
              )}
            </div>

            <div className="space-y-2">
              <h4 className="text-xs font-bold uppercase text-ink-subtle">Decision Audit Log</h4>
              {decisionLogs.slice(0, 25).map((log) => (
                <div key={log.id} className="rounded-lg border border-slate-100 p-2.5 text-[11px]">
                  <span className="font-bold uppercase text-sky-700">{log.decision}</span> &bull; Suggestion #{log.suggestion_id}
                  {log.notes && <p className="text-ink-muted mt-0.5">{log.notes}</p>}
                </div>
              ))}
            </div>
          </div>
        </div>
      )}

      <KeepOneOccurrenceModal
        isOpen={Boolean(keepOneModal)}
        occurrences={keepOneModal?.occurrences || []}
        title="Keep One Duplicate Image"
        description="Choose which image occurrence to retain in the cleaned dataset. Unselected occurrences will be removed on Apply; original uploads remain unchanged."
        busy={busySuggestionId === keepOneModal?.suggestionId}
        onCancel={() => setKeepOneModal(null)}
        onConfirm={(chosen) =>
          handleDecide(keepOneModal.suggestionId, 'approved', {
            selectedAction: 'keep_one',
            confirmDestructive: true,
            retainedRecordId: chosen.record_id,
            retainedRowNumber: chosen.row_number ?? null,
          })
        }
      />
    </DashboardLayout>
  );
}
