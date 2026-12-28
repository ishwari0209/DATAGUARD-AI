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
  FileSpreadsheet,
  FileUp,
  History,
  Loader2,
  Play,
  RotateCcw,
  Search,
  ShieldAlert,
  SkipForward,
  Trash2,
  Volume2,
  X,
  XCircle,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import AudioQualityEvaluationSection from '../components/analysis/AudioQualityEvaluationSection';
import AudioChartsSection from '../components/analysis/AudioChartsSection';
import KeepOneOccurrenceModal from '../components/analysis/KeepOneOccurrenceModal';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  applyAudioCorrections,
  bulkDecideAudioSuggestions,
  decideAudioSuggestion,
  downloadAudioQualityReport,
  downloadCleanedAudioDataset,
  fetchAuthorizedAudioPathBlobUrl,
  getAudioAnalysisResults,
  getAudioAnalysisStatus,
  getAudioCorrectionHistory,
  undoAudioCorrections,
  uploadReplacementAudio,
} from '../services/audioDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';

const BASE_TABS = [
  { id: 'missing_audio', label: 'Missing & Corrupt', overviewKey: 'missing_audio_count' },
  { id: 'duplicate_audio', label: 'Duplicates & Similarity', overviewKey: 'duplicate_audio_count' },
  { id: 'audio_signal', label: 'Signal Quality', overviewKey: 'audio_signal_count' },
  { id: 'audio_metadata', label: 'Metadata & Format', overviewKey: 'audio_metadata_count' },
];

const MULTIMODAL_TABS = [
  { id: 'text_metadata', label: 'Multimodal Transcripts', overviewKey: 'text_metadata_count' },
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

function fmtMetric(val, suffix = '') {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return '—';
  return `${Number(val).toFixed(1)}${suffix}`;
}

function AuthorizedAudioPlayer({ src, label, tone = 'slate' }) {
  const [blobUrl, setBlobUrl] = useState(null);
  const [loadingAudio, setLoadingAudio] = useState(false);

  useEffect(() => {
    let active = true;
    let currentUrl = null;
    if (!src || typeof fetchAuthorizedAudioPathBlobUrl !== 'function') {
      setBlobUrl(null);
      return undefined;
    }
    setLoadingAudio(true);
    fetchAuthorizedAudioPathBlobUrl(src)
      .then((url) => {
        if (!active) {
          if (url && typeof URL.revokeObjectURL === 'function') URL.revokeObjectURL(url);
          return;
        }
        currentUrl = url;
        setBlobUrl(url);
      })
      .catch(() => {
        if (active) setBlobUrl(null);
      })
      .finally(() => {
        if (active) setLoadingAudio(false);
      });
    return () => {
      active = false;
      if (currentUrl && typeof URL.revokeObjectURL === 'function') {
        URL.revokeObjectURL(currentUrl);
      }
    };
  }, [src]);

  const borderCls =
    tone === 'emerald'
      ? 'border-emerald-200 bg-emerald-50/40'
      : 'border-sky-100 bg-[#F8FCFF]';
  const titleCls = tone === 'emerald' ? 'text-emerald-800' : 'text-[#101828]';

  return (
    <div className={`rounded-xl border p-2.5 space-y-1.5 ${borderCls}`}>
      <div className="flex items-center justify-between gap-2">
        <span className={`text-[10px] font-bold uppercase tracking-wide ${titleCls}`}>{label}</span>
        {loadingAudio && <Loader2 className="h-3 w-3 animate-spin text-sky-600" />}
      </div>
      <audio
        controls
        preload="none"
        src={blobUrl || undefined}
        aria-label={label}
        className="w-full h-8"
      />
    </div>
  );
}

export default function AudioAnalysisDashboardPage() {
  const { runId } = useParams();
  const toast = useToast();
  const replaceInputRef = useRef(null);

  const [runStatus, setRunStatus] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [loadingIssues, setLoadingIssues] = useState(false);
  const [applying, setApplying] = useState(false);
  const [undoing, setUndoing] = useState(false);
  const [downloadingReport, setDownloadingReport] = useState(false);
  const [busySuggestionId, setBusySuggestionId] = useState(null);
  const [replaceTargetSuggId, setReplaceTargetSuggId] = useState(null);
  const [historyData, setHistoryData] = useState(null);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [error, setError] = useState('');

  const [activeTab, setActiveTab] = useState('missing_audio');
  const [severityFilter, setSeverityFilter] = useState('');
  const [statusFilter, setStatusFilter] = useState('');
  const [searchInput, setSearchInput] = useState('');
  const [searchQuery, setSearchQuery] = useState('');
  const [page, setPage] = useState(1);

  const [editingSuggestionId, setEditingSuggestionId] = useState(null);
  const [editDraft, setEditDraft] = useState('');
  const [editActionMode, setEditActionMode] = useState(null);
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

        const data = await getAudioAnalysisResults(runId, params);
        setResults(data);
        setRunStatus(data.run);
      } catch (err) {
        setError(extractApiError(err, 'Failed to load audio analysis results.'));
      } finally {
        setLoadingIssues(false);
        setLoading(false);
      }
    },
    [runId, activeTab, severityFilter, statusFilter, searchQuery, page]
  );

  const loadHistory = useCallback(async () => {
    try {
      const h = await getAudioCorrectionHistory(runId);
      setHistoryData(h);
    } catch {
      // non-critical prefetch
    }
  }, [runId]);

  useEffect(() => {
    let active = true;
    let timer = null;

    const poll = async () => {
      try {
        const st = await getAudioAnalysisStatus(runId);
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
          setError(extractApiError(err, 'Failed to fetch audio analysis status.'));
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
  const isMultimodal =
    results?.dataset?.dataset_mode === 'multimodal' || runStatus?.dataset_mode === 'multimodal';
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
          !['near_audio_duplicate', 'audio_label_conflict'].includes(s.issue_type) &&
          !['replace_audio', 'edit_url', 'replace_url'].includes(s.recommended_action) &&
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
      const res = await decideAudioSuggestion(suggestionId, payload);
      toast.success(res.message || `Suggestion ${decision}.`, 'Decision Saved');
      setEditingSuggestionId(null);
      setEditDraft('');
      setEditActionMode(null);
      setConfirmModal(null);
      setKeepOneModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update audio decision.'));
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
      const res = await uploadReplacementAudio(targetId, file);
      toast.success(res.message || 'Replacement audio uploaded & approved.', 'Replacement Staged');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to upload replacement audio.'));
    } finally {
      setBusySuggestionId(null);
      setReplaceTargetSuggId(null);
    }
  };

  const handleBulkApproveSafe = async () => {
    if (safeCategoryPendingIds.length === 0) return;
    try {
      const res = await bulkDecideAudioSuggestions(runId, {
        suggestion_ids: safeCategoryPendingIds,
        decision: 'approved',
      });
      toast.success(res.message || 'Safe audio fixes approved.', 'Bulk Decision Saved');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Bulk approval failed.'));
    }
  };

  const executeApply = async () => {
    if (applying) return;
    try {
      setApplying(true);
      const res = await applyAudioCorrections(runId);
      toast.success(res.message, 'Cleaned Audio Export Generated');
      setConfirmModal(null);
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to apply approved audio corrections.'));
    } finally {
      setApplying(false);
    }
  };

  const handleApply = () => {
    const approvedCount = results?.suggestion_counts?.approved ?? 0;
    if (approvedCount === 0 || applying) return;
    const destructiveCount = suggestions.filter(
      (s) =>
        s.status === 'approved' &&
        ['remove_row', 'keep_original_delete_copy', 'delete_both'].includes(s.recommended_action)
    ).length;

    if (destructiveCount > 0) {
      setConfirmModal({
        title: 'Confirm Applying Audio Corrections & Removals',
        description: `Apply ${approvedCount} approved correction(s) (including ${destructiveCount} recording removal(s)) to a new cleaned ZIP export? Original uploaded audio files remain untouched.`,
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
      const res = await undoAudioCorrections(runId, payload);
      toast.info(res.message, 'Corrections Reverted');
      await Promise.all([fetchResults(page, { silent: true }), loadHistory()]);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to undo audio corrections.'));
    } finally {
      setUndoing(false);
    }
  };

  const handleDownloadCleaned = async (exp) => {
    try {
      await downloadCleanedAudioDataset(runId, exp.filename, exp.id);
      toast.success(`Downloaded "${exp.filename}".`, 'Cleaned Export Downloaded');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download cleaned audio ZIP.'));
    }
  };

  const handleDownloadReport = async (format) => {
    if (downloadingReport) return;
    try {
      setDownloadingReport(true);
      await downloadAudioQualityReport(runId, format);
      toast.success(`Downloaded ${format.toUpperCase()} audio quality report.`, 'Report Downloaded');
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download quality report.'));
    } finally {
      setDownloadingReport(false);
    }
  };

  if (loading && !runStatus) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading audio quality analysis...</span>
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
                  Running {runStatus.dataset_mode === 'multimodal' ? 'Audio-Multimodal' : 'Audio'} Quality Detection Pipeline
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
              Audio Analysis Run Failed
            </h2>
            <p className="text-sm text-rose-700">{runStatus.error_message || 'Unknown error'}</p>
          </div>
        </div>
      </DashboardLayout>
    );
  }

  const overview = results?.overview || {};
  const dataset = results?.dataset;
  const audioStats = dataset?.audio_stats || {};
  const issues = results?.issues || [];
  const suggestionCounts = results?.suggestion_counts || { total: 0, pending: 0, approved: 0, rejected: 0, applied: 0 };
  const cleanedExports = results?.cleaned_exports || [];
  const activeExport = cleanedExports[0] || null;
  const historyBatches = historyData?.history_batches || [];
  const decisionLogs = historyData?.decision_logs || [];
  const totalPages = results?.total_pages || 1;
  const hasSuggestions = suggestions.length > 0;
  const sevCounts = overview.severity_counts || {};

  const overviewCards = [
    { label: 'Records / Readable', value: `${overview.total_records ?? 0} / ${overview.readable_audio_files ?? 0}` },
    { label: 'Audio Files', value: overview.total_audio_files ?? 0 },
    { label: 'Issues Detected', value: overview.total_issues ?? 0, accent: 'text-sky-700' },
    {
      label: 'Severity (H/M/L)',
      value: `${sevCounts.high ?? 0} / ${sevCounts.medium ?? 0} / ${sevCounts.low ?? 0}`,
    },
    { label: 'Exact Dup (SHA-256)', value: overview.exact_duplicate_count ?? 0 },
    { label: 'Near Dup (DSP)', value: overview.near_duplicate_count ?? 0 },
    { label: 'Dominant Format', value: overview.dominant_format || audioStats.dominant_format || 'Mixed' },
    { label: 'Total Duration', value: `${audioStats.total_duration_seconds ?? 0}s` },
  ];

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <input
          ref={replaceInputRef}
          type="file"
          accept=".wav,.mp3,.flac,.ogg,.m4a,.aac,.wma,.aiff,.aif,.opus"
          onChange={handleReplacementFilePicked}
          className="hidden"
        />

        {/* Header + Apply / Cleaned ZIP / Report Exports / History */}
        <div className="flex flex-col xl:flex-row xl:items-center justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <div>
            <Link
              to={dataset ? `/audio-datasets/${dataset.id}` : '/datasets'}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800 mb-1.5"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Audio Preview
            </Link>
            <h1 className="text-2xl font-bold text-[#101828] flex items-center gap-2.5">
              <Volume2 className="w-6 h-6 text-amber-600" />
              {isMultimodal ? 'Audio-Multimodal' : 'Audio'} Quality Dashboard &amp; Corrections
            </h1>
            <p className="text-xs text-ink-muted mt-1">
              Dataset: <strong className="text-[#101828]">{dataset?.filename || `#${runId}`}</strong> &bull;
              Sample Rate: <strong className="text-[#101828]">{overview.dominant_sample_rate ? `${overview.dominant_sample_rate} Hz` : 'Varied'}</strong> &bull;
              Original audio files strictly preserved
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 shrink-0">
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
              onClick={() => handleDownloadReport('json')}
              disabled={downloadingReport}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3.5 py-2 text-xs font-semibold text-sky-900"
            >
              <Download className="w-3.5 h-3.5 text-sky-600" />
              Report (JSON)
            </button>

            <button
              type="button"
              onClick={() => handleDownloadReport('csv')}
              disabled={downloadingReport}
              className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3.5 py-2 text-xs font-semibold text-sky-900"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-sky-600" />
              Report (CSV)
            </button>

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

        {/* Overview KPI Cards */}
        <div className="grid grid-cols-2 sm:grid-cols-4 xl:grid-cols-8 gap-3">
          {overviewCards.map((c) => (
            <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-3.5 shadow-card">
              <p className="text-[11px] text-ink-subtle leading-tight">{c.label}</p>
              <p className={`text-lg font-bold mt-1.5 ${c.accent || 'text-[#101828]'}`}>{c.value}</p>
            </div>
          ))}
        </div>

        {/* Before & After Audio DQS Section */}
        <AudioQualityEvaluationSection qualityEvaluation={results?.quality_evaluation} />

        {/* Visualizations */}
        <AudioChartsSection
          overview={overview}
          audioStats={audioStats}
          suggestionCounts={suggestionCounts}
        />

        {/* Category Tabs + Correction Status Summary */}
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
                placeholder="Search audio path, record..."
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

        {/* Issue Management & Inline Correction Review */}
        <div className="space-y-4">
          {loadingIssues ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 flex items-center justify-center gap-2 text-xs text-ink-muted">
              <Loader2 className="w-4 h-4 animate-spin text-sky-600" />
              <span>Loading audio issues...</span>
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
              const isManualDup = ['near_audio_duplicate', 'exact_audio_duplicate'].includes(iss.issue_type);
              const isPotentialConflict =
                iss.issue_type === 'potential_key_conflict' || sugg?.recommended_action === 'manual_review';
              const isDismissedFalsePositive =
                sugg?.recommended_action === 'dismiss_issue' ||
                sugg?.recommended_action === 'mark_false_positive' ||
                Boolean(sugg?.evidence?.dismissed_false_positive);
              const isUrlRecord = Boolean(
                iss.details?.is_url_record || sugg?.evidence?.reference_values?.is_url_record
              );
              const procResult = sugg?.evidence?.processing_result || null;
              const beforeMetrics = procResult?.before_metrics || iss.details || {};
              const afterMetrics = procResult?.after_metrics || null;
              const originalAudioUrl =
                procResult?.original_audio_url ||
                (dataset?.id && iss.record_id && !isUrlRecord && iss.issue_category !== 'missing_audio'
                  ? `/api/audio-datasets/${dataset.id}/records/${encodeURIComponent(iss.record_id)}/audio`
                  : null);
              const cleanedAudioUrl =
                procResult?.cleaned_audio_url ||
                (isApplied && activeExport && iss.record_id
                  ? `/api/audio-analysis/${runId}/cleaned/records/${encodeURIComponent(iss.record_id)}/audio`
                  : null);
              const showAudioComparisonPlayers =
                iss.issue_category === 'audio_signal' || Boolean(cleanedAudioUrl);
              const procStatusLabel =
                procResult?.processing_status || sugg?.status || 'pending';
              const isClippingManualWarning = iss.issue_type === 'audio_clipping';

              return (
                <div
                  key={iss.id}
                  data-testid={`audio-issue-card-${iss.id}`}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-4"
                >
                  <div className="flex flex-col md:flex-row md:items-start justify-between gap-4">
                    <div className="flex items-start gap-3.5 min-w-0">
                      <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-700">
                        <Volume2 className="h-5 w-5" />
                      </div>
                      <div className="min-w-0 space-y-1">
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
                          <span className="text-xs font-mono text-ink-subtle">
                            {iss.record_id} {iss.row_number ? `(Row ${iss.row_number})` : ''}
                          </span>
                          {sugg && (
                            <span
                              className={`rounded-full border px-2.5 py-0.5 text-[10px] font-bold uppercase ${
                                STATUS_BADGE[sugg.status] || STATUS_BADGE.pending
                              }`}
                            >
                              {sugg.status}
                            </span>
                          )}
                          {sugg?.requires_manual_review && !isDismissedFalsePositive && (
                            <span className="rounded-full bg-amber-50 border border-amber-200 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                              Manual Review Required
                            </span>
                          )}
                          {isDismissedFalsePositive && (
                            <span className="rounded-full bg-slate-100 border border-slate-300 px-2 py-0.5 text-[10px] font-semibold text-slate-700">
                              False Positive Dismissed
                            </span>
                          )}
                        </div>
                        <p className="text-sm font-semibold text-[#101828] break-all">
                          {iss.audio_path || iss.observed_value || iss.record_id}
                        </p>
                        <p className="text-xs text-ink-muted">{iss.explanation}</p>

                        {(iss.details?.hashes?.length > 0 || iss.details?.audio_paths?.length > 0) && (
                          <div className="mt-1.5 rounded-lg border border-sky-100 bg-[#F8FCFF] px-3 py-2 text-[11px] space-y-1">
                            <div className="flex flex-wrap items-center gap-3 font-semibold text-[#101828]">
                              {iss.similarity_score !== null && iss.similarity_score !== undefined && (
                                <span>Similarity: {Math.round(iss.similarity_score * 100)}%</span>
                              )}
                              {iss.details?.hamming_distance !== undefined && (
                                <span>DSP Hamming Distance: {iss.details.hamming_distance}/64</span>
                              )}
                              {iss.details?.sha256_hash && (
                                <span className="font-mono text-ink-subtle">
                                  SHA-256: {iss.details.sha256_hash.slice(0, 16)}...
                                </span>
                              )}
                            </div>
                          </div>
                        )}

                        {sugg && (
                          <p className="text-[11px] text-ink-subtle">
                            Suggested Action:{' '}
                            <strong className="text-[#101828]">{sugg.recommended_action}</strong>
                            {sugg.suggested_value ? ` (${sugg.suggested_value})` : ''} &bull; Confidence:{' '}
                            <strong className="text-[#101828]">{Math.round((sugg.confidence || 0) * 100)}%</strong>
                            {' '}&bull; Status:{' '}
                            <strong className="capitalize text-[#101828]">{procStatusLabel}</strong>
                          </p>
                        )}
                        {(procResult?.correction_method ||
                          beforeMetrics?.loudness_lufs != null ||
                          beforeMetrics?.rms_volume_db != null ||
                          beforeMetrics?.noise_floor_db != null ||
                          beforeMetrics?.clarity_score != null ||
                          afterMetrics) && (
                          <div className="mt-2 rounded-xl border border-sky-100 bg-[#F8FCFF] p-3 text-[11px] space-y-1.5">
                            {procResult?.correction_method && (
                              <p className="font-semibold text-emerald-800">
                                Enhancement Method: {procResult.correction_method}
                              </p>
                            )}
                            {procResult?.processing_error && (
                              <p className="font-semibold text-rose-700">
                                Processing Failed: {procResult.processing_error}
                              </p>
                            )}
                            <div className="flex flex-wrap gap-x-4 gap-y-1 font-mono text-[11px] text-[#101828]">
                              {(beforeMetrics?.loudness_lufs != null ||
                                beforeMetrics?.rms_volume_db != null ||
                                afterMetrics?.loudness_lufs != null) && (
                                <span>
                                  Loudness:{' '}
                                  {fmtMetric(beforeMetrics?.loudness_lufs ?? beforeMetrics?.rms_volume_db, ' LUFS')}
                                  {afterMetrics
                                    ? ` → ${fmtMetric(afterMetrics?.loudness_lufs ?? afterMetrics?.rms_volume_db, ' LUFS')}`
                                    : ''}
                                </span>
                              )}
                              {(beforeMetrics?.noise_floor_db != null || afterMetrics?.noise_floor_db != null) && (
                                <span>
                                  Noise Floor: {fmtMetric(beforeMetrics?.noise_floor_db, ' dBFS')}
                                  {afterMetrics ? ` → ${fmtMetric(afterMetrics?.noise_floor_db, ' dBFS')}` : ''}
                                </span>
                              )}
                              {(beforeMetrics?.estimated_snr_db != null || afterMetrics?.estimated_snr_db != null) && (
                                <span>
                                  SNR: {fmtMetric(beforeMetrics?.estimated_snr_db, ' dB')}
                                  {afterMetrics ? ` → ${fmtMetric(afterMetrics?.estimated_snr_db, ' dB')}` : ''}
                                </span>
                              )}
                              {(beforeMetrics?.clarity_score != null || afterMetrics?.clarity_score != null) && (
                                <span>
                                  Signal Clarity: {fmtMetric(beforeMetrics?.clarity_score, '/100')}
                                  {afterMetrics ? ` → ${fmtMetric(afterMetrics?.clarity_score, '/100')}` : ''}
                                </span>
                              )}
                              {(beforeMetrics?.silence_pct != null || afterMetrics?.silence_pct != null) && (
                                <span>
                                  Silence: {fmtMetric(beforeMetrics?.silence_pct, '%')}
                                  {afterMetrics ? ` → ${fmtMetric(afterMetrics?.silence_pct, '%')}` : ''}
                                </span>
                              )}
                            </div>
                          </div>
                        )}
                        {isClippingManualWarning && !isApplied && (
                          <p className="mt-1 text-[11px] font-medium text-amber-800">
                            Clipping removes peak waveform data that cannot be reliably recovered; review manually, replace audio, or choose optional headroom attenuation.
                          </p>
                        )}
                        {showAudioComparisonPlayers && (originalAudioUrl || cleanedAudioUrl) && (
                          <div className="mt-2.5 grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                            {originalAudioUrl && (
                              <AuthorizedAudioPlayer
                                src={originalAudioUrl}
                                label="Original Audio"
                                tone="slate"
                              />
                            )}
                            {cleanedAudioUrl && (
                              <AuthorizedAudioPlayer
                                src={cleanedAudioUrl}
                                label="Enhanced Audio"
                                tone="emerald"
                              />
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
                      </div>
                    </div>

                    <div className="flex flex-wrap items-center gap-2 shrink-0">
                      <button
                        type="button"
                        onClick={() => setDetailModal({ issue: iss, suggestion: sugg })}
                        className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                      >
                        <Eye className="w-3.5 h-3.5 text-sky-600" />
                        Details &amp; Evidence
                      </button>

                      {sugg && !isApplied && (
                        <>
                          {!isManualDup && !isPotentialConflict && sugg.recommended_action !== 'replace_audio' && !isUrlRecord && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => handleDecide(sugg.id, 'approved')}
                              className="inline-flex items-center gap-1 rounded-xl bg-emerald-600 hover:bg-emerald-700 px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50"
                            >
                              <Check className="w-3.5 h-3.5" />
                              Approve
                            </button>
                          )}

                          {!isManualDup && isClippingManualWarning && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                handleDecide(sugg.id, 'approved', { selectedAction: 'declip_normalize' })
                              }
                              className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900 disabled:opacity-50"
                            >
                              Attenuate Headroom (-1.5 dBFS)
                            </button>
                          )}

                          {!isManualDup && isPotentialConflict && !isClippingManualWarning && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                handleDecide(sugg.id, 'approved', { selectedAction: 'keep_both' })
                              }
                              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-900 disabled:opacity-50"
                            >
                              Keep Both
                            </button>
                          )}

                          {['missing_audio', 'audio_signal'].includes(iss.issue_category) && !isUrlRecord && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => handleTriggerReplace(sugg.id)}
                              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-800"
                            >
                              <FileUp className="w-3.5 h-3.5" />
                              Replace Audio
                            </button>
                          )}

                          {(isUrlRecord ||
                            ['edit_label', 'normalize_label', 'edit_transcript', 'edit_metadata'].includes(
                              sugg.recommended_action
                            ) ||
                            iss.issue_category === 'audio_metadata') && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => {
                                setEditingSuggestionId(sugg.id);
                                setEditActionMode(
                                  isUrlRecord
                                    ? 'edit_url'
                                    : sugg.recommended_action === 'edit_transcript'
                                    ? 'edit_transcript'
                                    : sugg.recommended_action.includes('label')
                                    ? 'edit_label'
                                    : 'edit_metadata'
                                );
                                setEditDraft(
                                  sugg.edited_value || sugg.suggested_value || iss.observed_value || ''
                                );
                              }}
                              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white hover:bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-[#101828]"
                            >
                              <Edit3 className="w-3.5 h-3.5 text-sky-600" />
                              Edit
                            </button>
                          )}

                          {isManualDup && (
                            <>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  handleDecide(sugg.id, 'approved', { selectedAction: 'keep_both' })
                                }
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
                                          preview: entry.audio_path || entry.record_id,
                                          is_first: idx === 0,
                                        }))
                                      : [
                                          {
                                            record_id: iss.matched_record_id || `${iss.record_id}_orig`,
                                            row_number: iss.details?.matched_row_number ?? null,
                                            preview:
                                              iss.matched_audio_path || iss.matched_record_id || 'Original Audio',
                                            is_first: true,
                                          },
                                          {
                                            record_id: iss.record_id,
                                            row_number: iss.row_number ?? null,
                                            preview: iss.audio_path || iss.record_id || 'Duplicate Audio',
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
                                onClick={() =>
                                  handleDecide(sugg.id, 'approved', {
                                    selectedAction: 'keep_original_delete_copy',
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-xl bg-amber-600 hover:bg-amber-700 px-3 py-1.5 text-xs font-semibold text-white"
                              >
                                Keep Original &amp; Remove Copy
                              </button>
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() =>
                                  setConfirmModal({
                                    title: 'Confirm Deleting Both Audio Recordings',
                                    description: `Remove both '${iss.matched_audio_path}' and '${iss.audio_path}' from the cleaned export? Originals remain safe.`,
                                    confirmLabel: 'Remove Both',
                                    onConfirm: () =>
                                      handleDecide(sugg.id, 'approved', {
                                        selectedAction: 'delete_both',
                                        confirmDestructive: true,
                                      }),
                                  })
                                }
                                className="inline-flex items-center gap-1 rounded-xl bg-rose-600 hover:bg-rose-700 px-3 py-1.5 text-xs font-semibold text-white"
                              >
                                <Trash2 className="w-3.5 h-3.5" />
                                Delete Both
                              </button>
                            </>
                          )}

                          {!isManualDup && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                handleDecide(sugg.id, 'approved', { selectedAction: 'skip_record' })
                              }
                              className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700"
                            >
                              <SkipForward className="w-3.5 h-3.5" />
                              Skip
                            </button>
                          )}

                          {!isManualDup && sugg.recommended_action !== 'remove_row' && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                handleDecide(sugg.id, 'approved', {
                                  selectedAction: 'remove_row',
                                  confirmDestructive: true,
                                })
                              }
                              className="inline-flex items-center gap-1 rounded-xl border border-rose-200 bg-rose-50 hover:bg-rose-100 px-3 py-1.5 text-xs font-semibold text-rose-700"
                            >
                              <Trash2 className="w-3.5 h-3.5" />
                              Remove Row
                            </button>
                          )}

                          <button
                            type="button"
                            disabled={isBusy}
                            title="Mark this detection as a false positive and dismiss it"
                            onClick={() =>
                              handleDecide(sugg.id, 'approved', { selectedAction: 'dismiss_issue' })
                            }
                            className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-900 disabled:opacity-50"
                          >
                            <XCircle className="w-3.5 h-3.5" />
                            Mark as False Positive
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => handleDecide(sugg.id, 'rejected')}
                            className="inline-flex items-center gap-1 rounded-xl border border-slate-200 bg-white hover:bg-slate-50 px-3 py-1.5 text-xs font-semibold text-slate-700"
                          >
                            <X className="w-3.5 h-3.5" />
                            Reject
                          </button>
                        </>
                      )}

                      {sugg && isApplied && (
                        <button
                          type="button"
                          disabled={undoing}
                          onClick={() => handleUndo({ suggestion_id: sugg.id, target_status: 'pending' })}
                          className="inline-flex items-center gap-1 rounded-xl border border-amber-200 bg-amber-50 hover:bg-amber-100 px-3 py-1.5 text-xs font-semibold text-amber-800"
                        >
                          <RotateCcw className="w-3.5 h-3.5" />
                          Undo
                        </button>
                      )}
                    </div>
                  </div>

                  {isEditing && (
                    <div className="flex flex-wrap items-center gap-2 rounded-xl border border-sky-200 bg-[#F7FBFF] p-3">
                      <input
                        type="text"
                        value={editDraft}
                        onChange={(e) => setEditDraft(e.target.value)}
                        placeholder="Enter updated URL, transcript, label, or parameter..."
                        className="flex-1 min-w-[220px] h-9 rounded-lg border border-sky-200 bg-white px-3 text-xs text-[#101828]"
                      />
                      <button
                        type="button"
                        onClick={() =>
                          handleDecide(sugg.id, 'approved', {
                            selectedAction: editActionMode,
                            editedValue: editDraft,
                          })
                        }
                        className="rounded-lg bg-[#101828] px-3.5 py-2 text-xs font-semibold text-white"
                      >
                        Save &amp; Approve
                      </button>
                      <button
                        type="button"
                        onClick={() => {
                          setEditingSuggestionId(null);
                          setEditDraft('');
                        }}
                        className="rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700"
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
          <div className="flex items-center justify-center gap-3 text-xs">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-1.5 disabled:opacity-40"
            >
              <ChevronLeft className="w-4 h-4" />
              Previous
            </button>
            <span className="font-mono text-ink-muted">
              Page {page} of {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="inline-flex items-center gap-1 rounded-xl border border-sky-200 bg-white px-3 py-1.5 disabled:opacity-40"
            >
              Next
              <ChevronRight className="w-4 h-4" />
            </button>
          </div>
        )}

        {/* Confirmation Modal */}
        {confirmModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4">
            <div className="max-w-md w-full rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4">
              <div className="flex items-start gap-3">
                <ShieldAlert className="w-6 h-6 text-rose-600 shrink-0 mt-0.5" />
                <div>
                  <h3 className="text-base font-bold text-[#101828]">{confirmModal.title}</h3>
                  <p className="text-xs text-ink-muted mt-1">{confirmModal.description}</p>
                </div>
              </div>
              <div className="flex justify-end gap-2">
                <button
                  type="button"
                  onClick={() => setConfirmModal(null)}
                  className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  onClick={confirmModal.onConfirm}
                  className="rounded-xl bg-rose-600 hover:bg-rose-700 px-4 py-2 text-xs font-semibold text-white"
                >
                  {confirmModal.confirmLabel}
                </button>
              </div>
            </div>
          </div>
        )}

        {/* Details & Evidence Modal */}
        {detailModal && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4">
            <div className="max-w-2xl w-full rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4 max-h-[85vh] overflow-y-auto">
              <div className="flex items-center justify-between border-b border-sky-100 pb-3">
                <h3 className="text-base font-bold text-[#101828]">
                  Issue Evidence &amp; Reasoning ({detailModal.issue.issue_type})
                </h3>
                <button
                  type="button"
                  onClick={() => setDetailModal(null)}
                  className="rounded-lg p-1 hover:bg-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <div className="space-y-3 text-xs">
                <p className="text-[#101828]">
                  <strong>Explanation:</strong> {detailModal.issue.explanation}
                </p>
                {detailModal.suggestion && (
                  <p className="text-[#101828]">
                    <strong>Expected Impact:</strong> {detailModal.suggestion.expected_impact}
                  </p>
                )}
                {(detailModal.suggestion?.evidence?.processing_result ||
                  (detailModal.issue.issue_category === 'audio_signal' && dataset?.id)) && (
                  <div className="rounded-xl border border-sky-100 bg-[#F8FCFF] p-3 space-y-2.5">
                    <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
                      {(detailModal.suggestion?.evidence?.processing_result?.original_audio_url ||
                        (dataset?.id && detailModal.issue.record_id)) && (
                        <AuthorizedAudioPlayer
                          src={
                            detailModal.suggestion?.evidence?.processing_result?.original_audio_url ||
                            `/api/audio-datasets/${dataset.id}/records/${encodeURIComponent(detailModal.issue.record_id)}/audio`
                          }
                          label="Original Audio"
                          tone="slate"
                        />
                      )}
                      {detailModal.suggestion?.evidence?.processing_result?.cleaned_audio_url && (
                        <AuthorizedAudioPlayer
                          src={detailModal.suggestion.evidence.processing_result.cleaned_audio_url}
                          label="Enhanced Audio"
                          tone="emerald"
                        />
                      )}
                    </div>
                    {detailModal.suggestion?.evidence?.processing_result && (
                      <div className="space-y-1 text-[11px] bg-white rounded-lg border border-emerald-200 p-2.5">
                        <p>
                          <strong>Enhancement Method:</strong>{' '}
                          {detailModal.suggestion.evidence.processing_result.correction_method ||
                            detailModal.suggestion.recommended_action}
                        </p>
                        <p>
                          <strong>Processing Status:</strong>{' '}
                          <span className="capitalize">
                            {detailModal.suggestion.evidence.processing_result.processing_status}
                          </span>
                        </p>
                        <div className="flex flex-wrap gap-3 font-mono pt-1">
                          <span>
                            Loudness:{' '}
                            {fmtMetric(
                              detailModal.suggestion.evidence.processing_result.before_metrics?.loudness_lufs ??
                                detailModal.suggestion.evidence.processing_result.before_metrics?.rms_volume_db,
                              ' LUFS'
                            )}{' '}
                            &rarr;{' '}
                            {fmtMetric(
                              detailModal.suggestion.evidence.processing_result.after_metrics?.loudness_lufs ??
                                detailModal.suggestion.evidence.processing_result.after_metrics?.rms_volume_db,
                              ' LUFS'
                            )}
                          </span>
                          <span>
                            Noise:{' '}
                            {fmtMetric(detailModal.suggestion.evidence.processing_result.before_metrics?.noise_floor_db, ' dBFS')}{' '}
                            &rarr;{' '}
                            {fmtMetric(detailModal.suggestion.evidence.processing_result.after_metrics?.noise_floor_db, ' dBFS')}
                          </span>
                          <span>
                            Clarity:{' '}
                            {fmtMetric(detailModal.suggestion.evidence.processing_result.before_metrics?.clarity_score, '/100')}{' '}
                            &rarr;{' '}
                            {fmtMetric(detailModal.suggestion.evidence.processing_result.after_metrics?.clarity_score, '/100')}
                          </span>
                        </div>
                      </div>
                    )}
                  </div>
                )}
                <pre className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-3 text-[11px] overflow-x-auto">
                  {JSON.stringify(
                    {
                      issue_details: detailModal.issue.details,
                      evidence: detailModal.suggestion?.evidence,
                    },
                    null,
                    2
                  )}
                </pre>
              </div>
            </div>
          </div>
        )}

        {/* Correction History & Undo Modal */}
        {historyOpen && (
          <div className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4">
            <div className="max-w-3xl w-full rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4 max-h-[85vh] overflow-y-auto">
              <div className="flex items-center justify-between border-b border-sky-100 pb-3">
                <h3 className="text-base font-bold text-[#101828] flex items-center gap-2">
                  <History className="w-4 h-4 text-sky-600" />
                  Audio Correction History &amp; Undo
                </h3>
                <button
                  type="button"
                  onClick={() => setHistoryOpen(false)}
                  className="rounded-lg p-1 hover:bg-slate-100"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>

              {historyBatches.length === 0 ? (
                <p className="text-xs text-ink-muted py-4">No corrections have been applied yet.</p>
              ) : (
                <div className="space-y-2.5">
                  {historyBatches.map((batch) => (
                    <div
                      key={batch.export_id}
                      className="rounded-xl border border-sky-100 bg-[#F8FCFF] p-3.5 flex flex-wrap items-center justify-between gap-3 text-xs"
                    >
                      <div>
                        <p className="font-bold text-[#101828]">
                          {batch.filename}{' '}
                          <span
                            className={`ml-1.5 rounded-full px-2 py-0.5 text-[10px] uppercase ${
                              batch.status === 'undone'
                                ? 'bg-slate-200 text-slate-700'
                                : 'bg-emerald-100 text-emerald-800'
                            }`}
                          >
                            {batch.status}
                          </span>
                        </p>
                        <p className="text-ink-muted mt-0.5">
                          Applied: {batch.applied_count} &bull; Removed: {batch.removed_count ?? 0} &bull;
                          Replaced: {batch.replaced_count ?? 0} &bull; Processed: {batch.transformed_count ?? 0}
                          {batch.quality_score_after !== undefined && batch.quality_score_after !== null
                            ? ` • DQS After: ${batch.quality_score_after}`
                            : ''}
                        </p>
                      </div>
                      {batch.status === 'applied' && (
                        <div className="flex items-center gap-2">
                          <button
                            type="button"
                            onClick={() =>
                              handleDownloadCleaned({ id: batch.export_id, filename: batch.filename })
                            }
                            className="inline-flex items-center gap-1 rounded-lg bg-[#101828] px-3 py-1.5 text-[11px] font-semibold text-white"
                          >
                            <Download className="w-3 h-3" />
                            ZIP
                          </button>
                          <button
                            type="button"
                            disabled={undoing}
                            onClick={() => handleUndo({ export_id: batch.export_id, target_status: 'pending' })}
                            className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] font-semibold text-amber-800"
                          >
                            <RotateCcw className="w-3 h-3" />
                            Undo Batch
                          </button>
                        </div>
                      )}
                    </div>
                  ))}
                </div>
              )}

              {decisionLogs.length > 0 && (
                <div className="space-y-2 pt-2 border-t border-sky-100">
                  <h4 className="text-xs font-bold text-[#101828]">Decision Audit Log</h4>
                  <div className="max-h-48 overflow-y-auto divide-y divide-sky-100 text-[11px]">
                    {decisionLogs.map((log) => (
                      <div key={log.id} className="py-2 flex items-center justify-between gap-2">
                        <div>
                          <span className="font-semibold uppercase text-sky-800">{log.decision}</span>{' '}
                          <span className="text-ink-muted">
                            (Sugg #{log.suggestion_id}) {log.before_value ? `${log.before_value} → ` : ''}
                            {log.after_value}
                          </span>
                          {log.notes && <p className="text-ink-subtle">{log.notes}</p>}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}

        <KeepOneOccurrenceModal
          isOpen={Boolean(keepOneModal)}
          occurrences={keepOneModal?.occurrences || []}
          title="Keep One Duplicate Audio"
          description="Choose which audio recording occurrence to retain in the cleaned export. Unselected occurrences will be removed on Apply; original uploads remain unchanged."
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
      </PageTransition>
    </DashboardLayout>
  );
}
