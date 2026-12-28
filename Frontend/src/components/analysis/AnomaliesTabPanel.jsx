import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Check,
  CheckCircle2,
  CheckSquare,
  Edit3,
  Eye,
  FileCheck2,
  FilterX,
  RefreshCw,
  ShieldCheck,
  SlidersHorizontal,
  X,
} from 'lucide-react';
import ConfirmModal from '../common/ConfirmModal';
import PostCorrectionValidationCard from './PostCorrectionValidationCard';

const STATUS_META = {
  pending: {
    label: 'Pending Review',
    pill: 'bg-amber-50 text-amber-800 ring-amber-200',
  },
  verified: {
    label: 'Verified Legitimate',
    pill: 'bg-teal-50 text-teal-800 ring-teal-200',
  },
  verified_legitimate: {
    label: 'Verified Legitimate',
    pill: 'bg-teal-50 text-teal-800 ring-teal-200',
  },
  dismissed: {
    label: 'Dismissed Alert (False Positive)',
    pill: 'bg-slate-100 text-slate-700 ring-slate-300',
  },
  correction_proposed: {
    label: 'Correction Proposed',
    pill: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  },
  approved: {
    label: 'Approved (Ready to Apply)',
    pill: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  },
  applied: {
    label: 'Applied to Cleaned Dataset',
    pill: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
  },
  rejected: {
    label: 'Dismissed',
    pill: 'bg-slate-100 text-slate-700 ring-slate-300',
  },
};

const METHOD_BADGE = {
  'Standard Z-Score': 'bg-[#EAF6FF] text-sky-800 ring-sky-200',
  'Modified Z-Score': 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  IQR: 'bg-violet-50 text-violet-800 ring-violet-200',
  'Isolation Forest': 'bg-amber-50 text-amber-800 ring-amber-200',
  'Frequency Rarity': 'bg-teal-50 text-teal-800 ring-teal-200',
};

export default function AnomaliesTabPanel({
  suggestions = [],
  anomalyOverview = {},
  modelConfig = {},
  cleanedExports = [],
  applying = false,
  onApplyChanges,
  onAnomalyAction,
  onApplyAnomalyCorrection,
  onBulkAnomalyAction,
  onRescanAnomalies,
  onDownloadCleaned,
  onReanalyzeCleaned,
  reanalyzing = false,
}) {
  const savedThresholds = modelConfig?.thresholds || {};
  const [zScoreThreshold, setZScoreThreshold] = useState(savedThresholds.z_score_threshold ?? 3.0);
  const [modZThreshold, setModZThreshold] = useState(savedThresholds.modified_z_threshold ?? 3.5);
  const [iqrMultiplier, setIqrMultiplier] = useState(savedThresholds.iqr_multiplier ?? 1.5);
  const [symSkewMax, setSymSkewMax] = useState(savedThresholds.symmetric_skew_max ?? 0.5);
  const [strongSkewMin, setStrongSkewMin] = useState(savedThresholds.strong_skew_min ?? 1.0);
  const [rescanning, setRescanning] = useState(false);

  const [busyId, setBusyId] = useState(null);
  const [statusFilter, setStatusFilter] = useState('all');
  const [methodFilter, setMethodFilter] = useState('all');

  const [proposingId, setProposingId] = useState(null);
  const [draftValues, setDraftValues] = useState({});
  const [cardErrors, setCardErrors] = useState({});
  const [feedback, setFeedback] = useState(null);

  // Bulk selection & confirmation state
  const [selectedIds, setSelectedIds] = useState([]);
  const [bulkConfirmAction, setBulkConfirmAction] = useState(null); // 'verify_keep' | 'dismiss' | null
  const [bulkLoading, setBulkLoading] = useState(false);
  const selectAllRef = useRef(null);

  useEffect(() => {
    if (modelConfig?.thresholds) {
      const t = modelConfig.thresholds;
      if (t.z_score_threshold !== undefined) setZScoreThreshold(t.z_score_threshold);
      if (t.modified_z_threshold !== undefined) setModZThreshold(t.modified_z_threshold);
      if (t.iqr_multiplier !== undefined) setIqrMultiplier(t.iqr_multiplier);
      if (t.symmetric_skew_max !== undefined) setSymSkewMax(t.symmetric_skew_max);
      if (t.strong_skew_min !== undefined) setStrongSkewMin(t.strong_skew_min);
    }
  }, [modelConfig]);

  const anomalySuggs = useMemo(
    () => suggestions.filter((s) => s.issue_category === 'statistical_anomaly'),
    [suggestions]
  );

  const profilesList = useMemo(() => {
    const profMap = anomalyOverview?.column_profiles || {};
    return Object.values(profMap);
  }, [anomalyOverview]);

  const catProfilesList = useMemo(() => {
    const catMap = anomalyOverview?.categorical_profiles || {};
    return Object.values(catMap);
  }, [anomalyOverview]);

  const excludedList = useMemo(
    () => anomalyOverview?.excluded_columns || [],
    [anomalyOverview]
  );

  const methodGroups = useMemo(() => {
    const groups = new Map();
    anomalySuggs.forEach((s) => {
      const ev = s.evidence || {};
      const m = ev.selected_method || ev.detection_method || 'Isolation Forest';
      if (!groups.has(m)) groups.set(m, []);
      groups.get(m).push(s);
    });
    return Array.from(groups.entries());
  }, [anomalySuggs]);

  const counts = useMemo(() => {
    const isVerified = (s) =>
      s.status === 'verified' ||
      s.status === 'verified_legitimate' ||
      s.review_status === 'verified_legitimate';
    const pending = anomalySuggs.filter((s) => s.status === 'pending').length;
    const verified = anomalySuggs.filter(isVerified).length;
    const dismissed = anomalySuggs.filter(
      (s) => s.status === 'dismissed' || s.status === 'rejected'
    ).length;
    const proposed = anomalySuggs.filter((s) => s.status === 'correction_proposed').length;
    const approved = anomalySuggs.filter((s) => s.status === 'approved').length;
    const applied = anomalySuggs.filter((s) => s.status === 'applied').length;
    return {
      total: anomalySuggs.length,
      pending,
      verified,
      dismissed,
      proposed,
      approved,
      proposedOrApproved: proposed + approved,
      applied,
      eligibleCols: profilesList.length || (anomalyOverview?.analyzed_columns?.length ?? 0),
      excludedCols: excludedList.length,
    };
  }, [anomalySuggs, profilesList, excludedList, anomalyOverview]);

  const applyState = useMemo(() => {
    const latestExport = cleanedExports?.[0] || null;
    const report = latestExport?.validation_report || null;
    const isVerified = (s) =>
      s.status === 'verified' ||
      s.status === 'verified_legitimate' ||
      s.review_status === 'verified_legitimate';

    const currentVerifiedKeys = new Set(
      anomalySuggs.filter(isVerified).map((s) => `${s.row_number}:${s.target_column}`)
    );
    const currentDismissedKeys = new Set(
      anomalySuggs
        .filter((s) => s.status === 'dismissed' || s.status === 'rejected')
        .map((s) => `${s.row_number}:${s.target_column}`)
    );

    const exportedVerifiedKeys = new Set(
      (report?.verified_legitimate || []).map((v) => `${v.row_number}:${v.column_name}`)
    );
    const exportedDismissedKeys = new Set(
      (report?.dismissed_alerts || []).map((d) => `${d.row_number}:${d.column_name}`)
    );

    const setsEqual = (a, b) =>
      a.size === b.size && Array.from(a).every((item) => b.has(item));

    const reviewCount = currentVerifiedKeys.size + currentDismissedKeys.size;
    const hasUnappliedReviews =
      reviewCount > 0 &&
      (!latestExport ||
        !setsEqual(currentVerifiedKeys, exportedVerifiedKeys) ||
        !setsEqual(currentDismissedKeys, exportedDismissedKeys));

    const hasApplicableChanges = counts.approved > 0 || hasUnappliedReviews;

    return {
      approvedCount: counts.approved,
      verifiedCount: currentVerifiedKeys.size,
      dismissedCount: currentDismissedKeys.size,
      reviewCount,
      hasUnappliedReviews,
      hasApplicableChanges,
    };
  }, [anomalySuggs, counts.approved, cleanedExports]);

  const filteredAnomalies = useMemo(() => {
    return anomalySuggs.filter((s) => {
      if (statusFilter === 'pending' && s.status !== 'pending') return false;
      if (
        statusFilter === 'verified' &&
        s.status !== 'verified' &&
        s.status !== 'verified_legitimate' &&
        s.review_status !== 'verified_legitimate'
      ) {
        return false;
      }
      if (
        statusFilter === 'dismissed' &&
        s.status !== 'dismissed' &&
        s.status !== 'rejected'
      ) {
        return false;
      }
      if (
        statusFilter === 'proposed_approved' &&
        s.status !== 'correction_proposed' &&
        s.status !== 'approved'
      ) {
        return false;
      }
      if (statusFilter === 'applied' && s.status !== 'applied') return false;

      if (methodFilter !== 'all') {
        const ev = s.evidence || {};
        const m = ev.selected_method || ev.detection_method || 'Isolation Forest';
        if (m !== methodFilter) return false;
      }
      return true;
    });
  }, [anomalySuggs, statusFilter, methodFilter]);

  // Only pending anomalies are eligible for bulk Verify & Keep Value or Dismiss Alert
  const eligibleIdsSet = useMemo(
    () => new Set(anomalySuggs.filter((s) => s.status === 'pending').map((s) => s.id)),
    [anomalySuggs]
  );

  // Reconcile selection whenever underlying statuses change (remove resolved/ineligible items)
  useEffect(() => {
    setSelectedIds((prev) => {
      const next = prev.filter((id) => eligibleIdsSet.has(id));
      return next.length === prev.length ? prev : next;
    });
  }, [eligibleIdsSet]);

  const visibleEligibleIds = useMemo(
    () => filteredAnomalies.filter((s) => s.status === 'pending').map((s) => s.id),
    [filteredAnomalies]
  );

  const selectedVisibleIds = useMemo(() => {
    const visSet = new Set(visibleEligibleIds);
    return selectedIds.filter((id) => visSet.has(id));
  }, [selectedIds, visibleEligibleIds]);

  const allVisibleSelected =
    visibleEligibleIds.length > 0 && selectedVisibleIds.length === visibleEligibleIds.length;
  const someVisibleSelected =
    selectedVisibleIds.length > 0 && selectedVisibleIds.length < visibleEligibleIds.length;

  useEffect(() => {
    if (selectAllRef.current) {
      selectAllRef.current.indeterminate = someVisibleSelected;
    }
  }, [someVisibleSelected]);

  const toggleSelectOne = (id) => {
    if (!eligibleIdsSet.has(id)) return;
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const toggleSelectAllVisible = () => {
    const visSet = new Set(visibleEligibleIds);
    if (allVisibleSelected) {
      setSelectedIds((prev) => prev.filter((id) => !visSet.has(id)));
    } else {
      setSelectedIds((prev) => Array.from(new Set([...prev, ...visibleEligibleIds])));
    }
  };

  const handleConfirmBulkAction = async () => {
    if (!onBulkAnomalyAction || !bulkConfirmAction || selectedVisibleIds.length === 0) return;
    setBulkLoading(true);
    setFeedback(null);
    try {
      const res = await onBulkAnomalyAction(selectedVisibleIds, bulkConfirmAction);
      const actedIds = new Set(selectedVisibleIds);
      setSelectedIds((prev) => prev.filter((id) => !actedIds.has(id)));
      setBulkConfirmAction(null);
      setFeedback({
        type: res?.failed_count > 0 && res?.succeeded_count === 0 ? 'error' : 'success',
        message:
          res?.message ||
          `Completed bulk ${bulkConfirmAction === 'verify_keep' ? 'Keep Value' : 'Dismiss Alert'}.`,
      });
    } catch (err) {
      setBulkConfirmAction(null);
      setFeedback({
        type: 'error',
        message: err?.message || 'Bulk anomaly action failed.',
      });
    } finally {
      setBulkLoading(false);
    }
  };

  const runAction = async (id, action, replacementValue = null) => {
    if (!onAnomalyAction || busyId === id) return;
    setBusyId(id);
    setCardErrors((prev) => ({ ...prev, [id]: null }));
    setFeedback(null);
    try {
      const res = await onAnomalyAction(id, action, replacementValue);
      if (action === 'propose_correction') {
        setProposingId(null);
      }
      setFeedback({
        type: 'success',
        message: res?.message || 'Anomaly status updated.',
      });
    } catch (err) {
      const msg = err?.message || 'Action failed.';
      setCardErrors((prev) => ({ ...prev, [id]: msg }));
      setFeedback({ type: 'error', message: msg });
    } finally {
      setBusyId(null);
    }
  };

  const runApply = async (id) => {
    if (!onApplyAnomalyCorrection || busyId === id) return;
    setBusyId(id);
    setCardErrors((prev) => ({ ...prev, [id]: null }));
    setFeedback(null);
    try {
      const res = await onApplyAnomalyCorrection(id);
      setFeedback({
        type: 'success',
        message: res?.message || 'Approved correction applied to cleaned dataset.',
      });
    } catch (err) {
      const msg = err?.message || 'Unable to apply correction.';
      setCardErrors((prev) => ({ ...prev, [id]: msg }));
      setFeedback({ type: 'error', message: msg });
    } finally {
      setBusyId(null);
    }
  };

  const runApplyChanges = async () => {
    if (!onApplyChanges || !applyState.hasApplicableChanges || applying) return;
    setFeedback(null);
    try {
      const res = await onApplyChanges();
      if (res) {
        setFeedback({
          type: 'success',
          message:
            res.message ||
            'Applied anomaly changes and refreshed cleaned dataset & validation report.',
        });
      }
    } catch (err) {
      setFeedback({
        type: 'error',
        message: err?.message || 'Unable to apply anomaly changes.',
      });
    }
  };

  const handleRescan = async () => {
    if (!onRescanAnomalies) return;
    setRescanning(true);
    setFeedback(null);
    try {
      await onRescanAnomalies({
        z_score_threshold: Number(zScoreThreshold),
        modified_z_threshold: Number(modZThreshold),
        iqr_multiplier: Number(iqrMultiplier),
        symmetric_skew_max: Number(symSkewMax),
        strong_skew_min: Number(strongSkewMin),
      });
    } finally {
      setRescanning(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top 4 Lifecycle KPI Cards */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          { label: 'Pending Review', value: counts.pending, accent: 'text-amber-700' },
          { label: 'Verified Legitimate', value: counts.verified, accent: 'text-teal-700' },
          { label: 'Dismissed False Positives', value: counts.dismissed, accent: 'text-slate-700' },
          {
            label: 'Proposed / Approved / Applied',
            value: `${counts.proposedOrApproved} / ${counts.applied}`,
            accent: 'text-sky-700',
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
          >
            <p className="text-[11px] font-semibold text-ink-subtle">{card.label}</p>
            <p className={`mt-1 font-mono text-2xl font-bold ${card.accent}`}>{card.value}</p>
          </div>
        ))}
      </div>

      {/* Apply Changes Toolbar (consistent with Missing Values Apply Approved workflow) */}
      <div className="flex flex-col justify-between gap-3 rounded-2xl border border-sky-200/80 bg-white/95 px-5 py-4 shadow-card sm:flex-row sm:items-center">
        <div className="flex flex-wrap items-center gap-2 text-xs">
          <span className="font-bold text-[#101828]">Anomaly Actions Ready:</span>
          <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 font-semibold text-emerald-700 ring-1 ring-inset ring-emerald-200">
            {applyState.approvedCount} Approved
          </span>
          <span className="inline-flex items-center rounded-full bg-teal-50 px-2.5 py-0.5 font-semibold text-teal-800 ring-1 ring-inset ring-teal-200">
            {applyState.verifiedCount} Verified
          </span>
          <span className="inline-flex items-center rounded-full bg-slate-100 px-2.5 py-0.5 font-semibold text-slate-700 ring-1 ring-inset ring-slate-300">
            {applyState.dismissedCount} Dismissed
          </span>
          {counts.proposed > 0 && (
            <span className="inline-flex items-center rounded-full bg-indigo-50 px-2.5 py-0.5 font-semibold text-indigo-800 ring-1 ring-inset ring-indigo-200">
              {counts.proposed} Proposed (Needs Approval)
            </span>
          )}
        </div>

        <button
          type="button"
          disabled={!applyState.hasApplicableChanges || applying || !onApplyChanges}
          onClick={runApplyChanges}
          className="inline-flex shrink-0 items-center justify-center gap-1.5 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-sm transition-all hover:bg-emerald-700 disabled:cursor-not-allowed disabled:opacity-50"
        >
          <FileCheck2 className="h-4 w-4" />
          {applying
            ? 'Applying Changes...'
            : applyState.approvedCount > 0
              ? `Apply Changes (${applyState.approvedCount} Approved)`
              : applyState.hasUnappliedReviews
                ? `Apply Changes (${applyState.reviewCount} Reviewed)`
                : 'Apply Changes'}
        </button>
      </div>

      {cleanedExports.length > 0 && (
        <PostCorrectionValidationCard
          cleanedExport={cleanedExports[0]}
          onDownloadCleaned={onDownloadCleaned}
          onReanalyzeCleaned={onReanalyzeCleaned}
          reanalyzing={reanalyzing}
        />
      )}

      {/* Inline Feedback Banner */}
      {feedback && (
        <div
          className={`flex items-center justify-between gap-3 rounded-2xl border px-4 py-3 text-xs font-medium ${
            feedback.type === 'error'
              ? 'border-rose-200 bg-rose-50 text-rose-800'
              : 'border-emerald-200 bg-emerald-50 text-emerald-800'
          }`}
        >
          <div className="flex items-center gap-2">
            {feedback.type === 'error' ? (
              <AlertTriangle className="h-4 w-4 shrink-0" />
            ) : (
              <CheckCircle2 className="h-4 w-4 shrink-0" />
            )}
            <span>{feedback.message}</span>
          </div>
          <button
            type="button"
            onClick={() => setFeedback(null)}
            className="rounded-lg p-1 hover:bg-black/5"
            aria-label="Dismiss notification"
          >
            <X className="h-3.5 w-3.5" />
          </button>
        </div>
      )}

      {/* Configurable Heuristic Thresholds & Explicit Re-evaluation Bar */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Adaptive Method Selection &amp; Human-in-the-Loop Anomaly Lifecycle
            </div>
            <h3 className="mt-2 text-base font-bold text-[#101828]">
              Configure Detection Thresholds &amp; Re-evaluate Cleaned Data
            </h3>
            <p className="mt-0.5 text-xs text-ink-muted">
              Anomalies never auto-replace with mean or median. Verify legitimate extremes, dismiss
              false positives, or propose and explicitly approve validated replacements.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2 self-start">
            {cleanedExports.length > 0 && onReanalyzeCleaned && (
              <button
                type="button"
                disabled={reanalyzing}
                onClick={() => onReanalyzeCleaned(cleanedExports[0]?.id)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-300 bg-[#EAF6FF] px-4 py-2 text-xs font-semibold text-sky-800 shadow-sm hover:bg-sky-100 disabled:opacity-60"
              >
                <RefreshCw className={`h-3.5 w-3.5 ${reanalyzing ? 'animate-spin' : ''}`} />
                {reanalyzing ? 'Re-evaluating Cleaned...' : 'Re-evaluate Cleaned Dataset'}
              </button>
            )}
            {onRescanAnomalies && (
              <button
                type="button"
                disabled={rescanning}
                onClick={handleRescan}
                className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-60"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 text-brand-400 ${rescanning ? 'animate-spin' : ''}`}
                />
                {rescanning ? 'Re-scanning...' : 'Re-scan Thresholds'}
              </button>
            )}
          </div>
        </div>

        <div className="mt-4 grid grid-cols-2 gap-3 border-t border-sky-100 pt-4 sm:grid-cols-5">
          <label className="block text-xs">
            <span className="font-semibold text-ink-muted">Symmetric |Skew| &le;</span>
            <input
              type="number"
              step="0.1"
              min="0.1"
              max="2.0"
              value={symSkewMax}
              onChange={(e) => setSymSkewMax(e.target.value)}
              className="mt-1 w-full rounded-lg border border-sky-200 bg-[#F9FCFF] px-2.5 py-1.5 font-mono text-xs font-bold text-[#101828]"
            />
          </label>
          <label className="block text-xs">
            <span className="font-semibold text-ink-muted">Strong |Skew| &gt;</span>
            <input
              type="number"
              step="0.1"
              min="0.5"
              max="5.0"
              value={strongSkewMin}
              onChange={(e) => setStrongSkewMin(e.target.value)}
              className="mt-1 w-full rounded-lg border border-sky-200 bg-[#F9FCFF] px-2.5 py-1.5 font-mono text-xs font-bold text-[#101828]"
            />
          </label>
          <label className="block text-xs">
            <span className="font-semibold text-ink-muted">Standard |Z| &gt;</span>
            <input
              type="number"
              step="0.1"
              min="1.5"
              max="6.0"
              value={zScoreThreshold}
              onChange={(e) => setZScoreThreshold(e.target.value)}
              className="mt-1 w-full rounded-lg border border-sky-200 bg-[#F9FCFF] px-2.5 py-1.5 font-mono text-xs font-bold text-[#101828]"
            />
          </label>
          <label className="block text-xs">
            <span className="font-semibold text-ink-muted">Modified |Z| &gt;</span>
            <input
              type="number"
              step="0.1"
              min="1.5"
              max="8.0"
              value={modZThreshold}
              onChange={(e) => setModZThreshold(e.target.value)}
              className="mt-1 w-full rounded-lg border border-sky-200 bg-[#F9FCFF] px-2.5 py-1.5 font-mono text-xs font-bold text-[#101828]"
            />
          </label>
          <label className="block text-xs">
            <span className="font-semibold text-ink-muted">IQR Multiplier</span>
            <input
              type="number"
              step="0.1"
              min="0.5"
              max="5.0"
              value={iqrMultiplier}
              onChange={(e) => setIqrMultiplier(e.target.value)}
              className="mt-1 w-full rounded-lg border border-sky-200 bg-[#F9FCFF] px-2.5 py-1.5 font-mono text-xs font-bold text-[#101828]"
            />
          </label>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-amber-200 bg-amber-50/60 px-3.5 py-2.5 text-xs">
          <div className="flex items-center gap-2 text-amber-900">
            <ShieldCheck className="h-4 w-4 shrink-0 text-amber-700" />
            <span>
              <strong>Multivariate Isolation Forest:</strong>{' '}
              {modelConfig?.multivariate_enabled
                ? `Active across ${counts.eligibleCols} eligible genuine features (contamination=${modelConfig?.contamination}).`
                : modelConfig?.multivariate_skip_reason ||
                  'Skipped (requires >= 2 eligible numerical columns).'}
            </span>
          </div>
          <span className="font-mono text-[11px] font-semibold text-amber-800">
            {counts.excludedCols} column(s) excluded
          </span>
        </div>
      </div>

      {/* Adaptive Method Selection Report */}
      {(profilesList.length > 0 || catProfilesList.length > 0 || excludedList.length > 0) && (
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <div className="flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-sky-600" />
            <h3 className="text-base font-bold text-[#101828]">
              Adaptive Method Selection Report
            </h3>
          </div>
          <p className="mt-0.5 text-xs text-ink-muted">
            Full statistical profile computed strictly on genuine non-imputed values for every
            eligible numerical column, alongside excluded columns and reasons.
          </p>

          {profilesList.length > 0 && (
            <div className="custom-scrollbar mt-4 overflow-x-auto rounded-xl border border-sky-100">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">Column</th>
                    <th className="px-3 py-2.5 font-semibold">n / Miss% / Uniq</th>
                    <th className="px-3 py-2.5 font-semibold">Mean / Med</th>
                    <th className="px-3 py-2.5 font-semibold">Std / Var</th>
                    <th className="px-3 py-2.5 font-semibold">Q1..Q3 (IQR / MAD)</th>
                    <th className="px-3 py-2.5 font-semibold">Skew / Kurt</th>
                    <th className="px-3 py-2.5 font-semibold">Distribution &amp; Selected Method</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-sky-50 bg-white">
                  {profilesList.map((p) => {
                    const mBadge =
                      METHOD_BADGE[p.selected_method] || 'bg-slate-100 text-[#101828] ring-slate-200';
                    return (
                      <tr key={p.column} className="align-top hover:bg-[#F8FBFF]">
                        <td className="whitespace-nowrap px-3 py-3">
                          <span className="font-mono font-bold text-[#101828]">{p.column}</span>
                          <div className="mt-1 flex flex-wrap gap-1">
                            {p.is_mixed_type && (
                              <span className="rounded bg-amber-50 px-1.5 py-0.5 text-[10px] font-semibold text-amber-800">
                                Mixed ({p.non_numeric_excluded_count} ignored)
                              </span>
                            )}
                            {p.excluded_imputed_count > 0 && (
                              <span className="rounded bg-indigo-50 px-1.5 py-0.5 text-[10px] font-semibold text-indigo-800">
                                {p.excluded_imputed_count} imputed excl.
                              </span>
                            )}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-3 py-3 font-mono text-[11px] text-[#101828]">
                          {p.valid_count} / {p.missing_percentage}% / {p.unique_count}
                          <span className="block text-[10px] text-ink-subtle">
                            [{p.min}, {p.max}]
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-3 py-3 font-mono text-[11px] text-[#101828]">
                          {p.mean} / {p.median}
                        </td>
                        <td className="whitespace-nowrap px-3 py-3 font-mono text-[11px] text-ink-muted">
                          {p.std} / {p.variance}
                        </td>
                        <td className="whitespace-nowrap px-3 py-3 font-mono text-[11px] text-ink-muted">
                          [{p.q1}, {p.q3}]
                          <span className="block text-[10px] text-ink-subtle">
                            IQR={p.iqr}, MAD={p.mad}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-3 py-3 font-mono text-[11px] text-[#101828]">
                          {p.skewness} / {p.kurtosis}
                        </td>
                        <td className="max-w-xs px-3 py-3">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-semibold text-[#101828]">
                              {p.distribution_type}
                            </span>
                            <span
                              className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${mBadge}`}
                            >
                              {p.selected_method}
                            </span>
                            {p.low_statistical_confidence && (
                              <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                                Low Sample Conf.
                              </span>
                            )}
                          </div>
                          <p className="mt-1 text-[11px] leading-relaxed text-ink-muted">
                            {p.selection_reason}
                          </p>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}

          {catProfilesList.length > 0 && (
            <div className="custom-scrollbar mt-4 overflow-x-auto rounded-xl border border-teal-100">
              <table className="min-w-full divide-y divide-teal-100 text-left text-xs">
                <thead className="bg-teal-50/60 text-ink-subtle">
                  <tr>
                    <th className="px-3 py-2.5 font-semibold">Categorical Column</th>
                    <th className="px-3 py-2.5 font-semibold">n / Unique</th>
                    <th className="px-3 py-2.5 font-semibold">Core Categories (Coverage)</th>
                    <th className="px-3 py-2.5 font-semibold">Detector</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-teal-50 bg-white">
                  {catProfilesList.map((cp) => (
                    <tr key={cp.column} className="hover:bg-[#F8FBFF]">
                      <td className="px-3 py-2.5 font-mono font-bold text-[#101828]">
                        {cp.column}
                      </td>
                      <td className="px-3 py-2.5 font-mono text-[11px] text-[#101828]">
                        {cp.valid_count} / {cp.unique_count}
                      </td>
                      <td className="px-3 py-2.5 text-[11px] text-ink-muted">
                        <span className="font-mono font-semibold text-[#101828]">
                          {(cp.core_categories || []).join(', ')}
                        </span>{' '}
                        ({cp.core_coverage_pct}%)
                      </td>
                      <td className="px-3 py-2.5">
                        <span className="inline-flex rounded-full bg-teal-50 px-2 py-0.5 text-[10px] font-bold text-teal-800 ring-1 ring-inset ring-teal-200">
                          Frequency Rarity
                        </span>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {excludedList.length > 0 && (
            <div className="mt-4 rounded-xl border border-sky-100 bg-[#F9FCFF] p-4">
              <p className="flex items-center gap-1.5 text-xs font-bold text-[#101828]">
                <FilterX className="h-3.5 w-3.5 text-sky-600" />
                Excluded Columns ({excludedList.length})
              </p>
              <div className="mt-2 grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                {excludedList.map((ex) => (
                  <div
                    key={ex.column}
                    className="rounded-lg border border-sky-100 bg-white px-3 py-2 text-[11px]"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono font-bold text-[#101828]">{ex.column}</span>
                      <span className="rounded bg-slate-100 px-1.5 py-0.5 text-[10px] font-semibold text-ink-muted">
                        {ex.semantic_type}
                      </span>
                    </div>
                    <p className="mt-1 text-ink-subtle">{ex.reason}</p>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* Status & Method Filter Controls + Cards */}
      {anomalySuggs.length === 0 ? (
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-10 text-center shadow-card">
          <CheckCircle2 className="mx-auto h-9 w-9 text-emerald-600" />
          <h3 className="mt-3 text-base font-bold text-[#101828]">No Statistical Outliers Flagged</h3>
          <p className="mt-1 text-xs text-ink-muted">
            No observations exceeded the selected method bounds on eligible numerical columns.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          <div className="space-y-2.5 rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card text-xs">
            {/* Status Filter Pills */}
            <div className="flex flex-wrap items-center gap-2">
              <span className="px-1 font-semibold text-ink-subtle">Status:</span>
              {[
                { key: 'all', label: `All (${counts.total})` },
                { key: 'pending', label: `Pending (${counts.pending})` },
                { key: 'verified', label: `Verified (${counts.verified})` },
                { key: 'dismissed', label: `Dismissed (${counts.dismissed})` },
                {
                  key: 'proposed_approved',
                  label: `Proposed / Approved (${counts.proposedOrApproved})`,
                },
                { key: 'applied', label: `Applied (${counts.applied})` },
              ].map((sf) => (
                <button
                  key={sf.key}
                  type="button"
                  onClick={() => setStatusFilter(sf.key)}
                  className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                    statusFilter === sf.key
                      ? 'bg-[#101828] text-white'
                      : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF]'
                  }`}
                >
                  {sf.label}
                </button>
              ))}
            </div>

            {/* Detection Method Filter Pills */}
            <div className="flex flex-wrap items-center gap-2 border-t border-sky-100 pt-2.5">
              <span className="px-1 font-semibold text-ink-subtle">Method:</span>
              <button
                type="button"
                onClick={() => setMethodFilter('all')}
                className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                  methodFilter === 'all'
                    ? 'bg-sky-700 text-white'
                    : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF]'
                }`}
              >
                All Methods ({anomalySuggs.length})
              </button>
              {methodGroups.map(([mName, items]) => (
                <button
                  key={mName}
                  type="button"
                  onClick={() => setMethodFilter(mName)}
                  className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                    methodFilter === mName
                      ? 'bg-sky-700 text-white'
                      : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF]'
                  }`}
                >
                  {mName} ({items.length})
                </button>
              ))}
            </div>

            {/* Bulk Selection & Actions Toolbar */}
            <div className="flex flex-wrap items-center justify-between gap-3 border-t border-sky-100 pt-3">
              <div className="flex flex-wrap items-center gap-3">
                <label className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]">
                  <input
                    ref={selectAllRef}
                    type="checkbox"
                    checked={allVisibleSelected}
                    disabled={visibleEligibleIds.length === 0 || bulkLoading}
                    onChange={toggleSelectAllVisible}
                    aria-label="Select all visible pending anomalies"
                    className="h-4 w-4 rounded border-sky-300 text-sky-600 focus:ring-brand-400 disabled:opacity-50"
                  />
                  <span>
                    Select All Pending ({visibleEligibleIds.length})
                  </span>
                </label>

                <span className="inline-flex items-center gap-1 rounded-full bg-[#EAF6FF] px-2.5 py-1 text-[11px] font-bold text-sky-800">
                  <CheckSquare className="h-3.5 w-3.5" />
                  {selectedVisibleIds.length} selected
                </span>

                {selectedIds.length > 0 && (
                  <button
                    type="button"
                    disabled={bulkLoading}
                    onClick={() => setSelectedIds([])}
                    className="text-[11px] font-semibold text-ink-subtle underline-offset-2 hover:text-[#101828] hover:underline disabled:opacity-50"
                  >
                    Clear Selection
                  </button>
                )}
              </div>

              {onBulkAnomalyAction && (
                <div className="flex flex-wrap items-center gap-2">
                  <button
                    type="button"
                    disabled={selectedVisibleIds.length === 0 || bulkLoading}
                    onClick={() => setBulkConfirmAction('verify_keep')}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-teal-600 px-3.5 py-1.5 text-xs font-semibold text-white shadow-sm hover:bg-teal-700 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <Eye className="h-3.5 w-3.5" />
                    Keep All Selected Values
                  </button>
                  <button
                    type="button"
                    disabled={selectedVisibleIds.length === 0 || bulkLoading}
                    onClick={() => setBulkConfirmAction('dismiss')}
                    className="inline-flex items-center gap-1.5 rounded-xl border border-slate-300 bg-white px-3.5 py-1.5 text-xs font-semibold text-[#101828] shadow-sm hover:bg-slate-50 disabled:cursor-not-allowed disabled:opacity-50"
                  >
                    <X className="h-3.5 w-3.5" />
                    Dismiss All Selected Alerts
                  </button>
                </div>
              )}
            </div>
          </div>

          {filteredAnomalies.length === 0 ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 text-center text-xs text-ink-muted shadow-card">
              No anomaly findings match the active status and method filters.
            </div>
          ) : (
            <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
              {filteredAnomalies.map((item) => {
                const ev = item.evidence || {};
                const ref = ev.reference_values || {};
                const isApplied = item.status === 'applied';
                const isBusy = busyId === item.id;
                const isBulkEligible = item.status === 'pending';
                const isSelected = isBulkEligible && selectedIds.includes(item.id);
                const isProposing = proposingId === item.id;
                const hasProposal =
                  item.action_type === 'replace_value' && Boolean(item.proposed_value);
                const selectedMethod =
                  ev.selected_method || ev.detection_method || 'Isolation Forest';
                const otherMethods = ev.other_methods_flagged || ref.other_methods_flagged || [];
                const mBadge =
                  METHOD_BADGE[selectedMethod] || 'bg-slate-100 text-[#101828] ring-slate-200';
                const statusKey =
                  item.review_status === 'verified_legitimate'
                    ? 'verified_legitimate'
                    : item.status;
                const statusInfo = STATUS_META[statusKey] || STATUS_META.pending;
                const cardErr = cardErrors[item.id];
                const draftVal = draftValues[item.id] ?? '';

                return (
                  <div
                    key={item.id}
                    className={`flex flex-col justify-between rounded-2xl border p-5 shadow-card transition-all ${
                      isSelected
                        ? 'border-sky-500 bg-[#F4FAFF] ring-2 ring-sky-200'
                        : 'border-sky-200/80 bg-white/95'
                    }`}
                  >
                    <div>
                      <div className="flex flex-wrap items-start justify-between gap-2">
                        <div className="flex flex-wrap items-center gap-2">
                          <input
                            type="checkbox"
                            checked={isSelected}
                            disabled={!isBulkEligible || isBusy || bulkLoading}
                            onChange={() => toggleSelectOne(item.id)}
                            title={
                              isBulkEligible
                                ? 'Select anomaly for bulk Keep Value or Dismiss'
                                : `Status '${item.status}' is not eligible for bulk actions`
                            }
                            aria-label={`Select anomaly ${item.target_column} row ${item.row_number}`}
                            className="h-4 w-4 rounded border-sky-300 text-sky-600 focus:ring-brand-400 disabled:cursor-not-allowed disabled:opacity-40"
                          />
                          <span className="font-mono text-sm font-bold text-[#101828]">
                            {item.target_column}
                          </span>
                          <span className="rounded-full bg-[#EAF6FF] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
                            Row {item.row_number}
                          </span>
                          <span
                            className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${mBadge}`}
                          >
                            {selectedMethod}
                          </span>
                          {ev.low_statistical_confidence && (
                            <span className="rounded-full bg-amber-50 px-2 py-0.5 text-[10px] font-semibold text-amber-800">
                              Low Confidence (Small n)
                            </span>
                          )}
                        </div>
                        <div className="flex flex-wrap items-center gap-1.5">
                          <span
                            className={`inline-flex rounded-full px-2 py-0.5 text-[10px] font-bold ring-1 ring-inset ${
                              statusKey === 'verified_legitimate'
                                ? 'bg-emerald-50 text-emerald-700 ring-emerald-200'
                                : 'bg-amber-50 text-amber-800 ring-amber-200'
                            }`}
                          >
                            {statusKey === 'verified_legitimate' ? 'Valid' : 'Anomaly'}
                          </span>
                          <span
                            className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${statusInfo.pill}`}
                          >
                            {statusInfo.label}
                          </span>
                        </div>
                      </div>

                      <div className="mt-3 grid grid-cols-2 gap-2.5 rounded-xl border border-sky-100 bg-[#F9FCFF] p-3 sm:grid-cols-3">
                        <div>
                          <span className="block text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                            Original Value
                          </span>
                          <span className="mt-0.5 inline-flex items-center gap-1 font-mono text-sm font-bold text-amber-800">
                            <AlertTriangle className="h-3.5 w-3.5" />
                            {item.original_value}
                          </span>
                        </div>
                        <div>
                          <span className="block text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                            {selectedMethod === 'Frequency Rarity' ? 'Rarity Score / Ratio' : 'Anomaly Score / |Z|'}
                          </span>
                          <span className="mt-0.5 inline-flex items-center gap-1 font-mono text-xs font-bold text-[#101828]">
                            <Activity className="h-3.5 w-3.5 text-sky-600" />
                            {ref.anomaly_score ?? '—'} (|z|={ref.robust_z_score ?? '—'})
                          </span>
                        </div>
                        <div>
                          <span className="block text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                            {selectedMethod === 'Frequency Rarity' ? 'Core Categories' : 'Genuine Median / IQR'}
                          </span>
                          <span className="mt-0.5 block font-mono text-xs font-semibold text-[#101828]">
                            {selectedMethod === 'Frequency Rarity'
                              ? (ref.core_categories || []).join(', ') || '—'
                              : `${ref.reference_median ?? '—'} ([${ref.q1 ?? '—'}, ${ref.q3 ?? '—'}])`}
                          </span>
                        </div>
                      </div>

                      {!hasProposal &&
                        ref.optional_statistical_estimate !== null &&
                        ref.optional_statistical_estimate !== undefined && (
                          <p className="mt-2 rounded-lg border border-sky-100 bg-[#F9FCFF] px-3 py-1.5 font-mono text-[11px] text-ink-muted">
                            Optional estimate (not verified):{' '}
                            <strong className="text-[#101828]">
                              {String(ref.optional_statistical_estimate)}
                            </strong>{' '}
                            ({ref.optional_estimate_method || 'Statistical Estimate'})
                          </p>
                        )}

                      {hasProposal && (
                        <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-indigo-200 bg-indigo-50/60 px-3 py-2 text-xs">
                          <div className="flex items-center gap-2">
                            <span className="font-semibold text-indigo-900">Replacement:</span>
                            <span className="rounded bg-white px-2 py-0.5 font-mono text-rose-700 ring-1 ring-rose-200">
                              {item.original_value}
                            </span>
                            <ArrowRight className="h-3.5 w-3.5 text-indigo-600" />
                            <span className="rounded bg-white px-2 py-0.5 font-mono font-bold text-emerald-700 ring-1 ring-emerald-200">
                              {item.proposed_value}
                            </span>
                          </div>
                          <span className="text-[11px] font-semibold text-indigo-800">
                            {isApplied ? 'Applied to Cleaned Dataset' : 'Validated Against Rules'}
                          </span>
                        </div>
                      )}

                      {otherMethods.length > 0 && (
                        <div className="mt-2.5 flex flex-wrap items-center gap-1.5 text-[11px]">
                          <AlertCircle className="h-3.5 w-3.5 text-sky-600" />
                          <span className="font-semibold text-ink-muted">Also flagged by:</span>
                          {otherMethods.map((om) => (
                            <span
                              key={om}
                              className="rounded-md border border-sky-200 bg-[#F5FAFF] px-2 py-0.5 font-semibold text-[#101828]"
                            >
                              {om}
                            </span>
                          ))}
                        </div>
                      )}

                      <p className="mt-3 text-xs leading-relaxed text-ink-muted">
                        {item.explanation}
                      </p>
                      {ev.calculation && (
                        <p className="mt-1.5 rounded-lg bg-[#EAF6FF]/60 px-2.5 py-1.5 font-mono text-[11px] text-[#101828]">
                          {ev.calculation}
                        </p>
                      )}

                      {/* Inline Proposal Input Drawer */}
                      {isProposing && !isApplied && (
                        <div className="mt-3 rounded-xl border border-sky-200 bg-[#F6FBFF] p-3">
                          <label className="block text-[11px] font-semibold text-[#101828]">
                            Enter Validated Replacement for {item.target_column} (Row{' '}
                            {item.row_number})
                          </label>
                          <div className="mt-1.5 flex flex-wrap items-center gap-2">
                            <input
                              type="text"
                              value={draftVal}
                              onChange={(e) =>
                                setDraftValues((prev) => ({
                                  ...prev,
                                  [item.id]: e.target.value,
                                }))
                              }
                              placeholder="Enter replacement value..."
                              className="min-w-[160px] flex-1 rounded-lg border border-sky-200 bg-white px-3 py-1.5 font-mono text-xs text-[#101828] focus:border-sky-400 focus:outline-none"
                            />
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() =>
                                runAction(item.id, 'propose_correction', draftVal)
                              }
                              className="rounded-lg bg-[#101828] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-60"
                            >
                              {isBusy ? 'Validating...' : 'Save Proposal'}
                            </button>
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => setProposingId(null)}
                              className="rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-ink-muted hover:bg-slate-50"
                            >
                              Cancel
                            </button>
                          </div>
                          <p className="mt-1 text-[10px] text-ink-subtle">
                            Checked against column numeric dtype and active dataset validation rules.
                            Requires explicit approval before applying.
                          </p>
                        </div>
                      )}

                      {cardErr && (
                        <div className="mt-2.5 rounded-lg border border-rose-200 bg-rose-50 px-3 py-2 text-[11px] font-medium text-rose-800">
                          {cardErr}
                        </div>
                      )}
                    </div>

                    {/* Action Bar */}
                    <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-sky-100 pt-3">
                      <span className="text-[11px] font-medium text-ink-subtle">
                        {ev.distribution_type || selectedMethod}
                      </span>

                      {isApplied ? (
                        <span className="inline-flex items-center gap-1 rounded-lg bg-[#EAF6FF] px-3 py-1.5 text-xs font-semibold text-sky-800">
                          <CheckCircle2 className="h-3.5 w-3.5" />
                          Applied to Cleaned Export
                        </span>
                      ) : (
                        <div className="flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            disabled={
                              isBusy ||
                              item.status === 'verified' ||
                              item.status === 'verified_legitimate' ||
                              item.review_status === 'verified_legitimate'
                            }
                            onClick={() => runAction(item.id, 'verify_keep')}
                            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold ${
                              item.status === 'verified' ||
                              item.status === 'verified_legitimate' ||
                              item.review_status === 'verified_legitimate'
                                ? 'bg-teal-600 text-white'
                                : 'border border-teal-200 bg-white text-teal-800 hover:bg-teal-50'
                            } disabled:opacity-60`}
                          >
                            <Eye className="h-3.5 w-3.5" />
                            Verify &amp; Keep Value
                          </button>

                          <button
                            type="button"
                            disabled={isBusy || item.status === 'dismissed'}
                            onClick={() => runAction(item.id, 'dismiss')}
                            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold ${
                              item.status === 'dismissed'
                                ? 'bg-slate-600 text-white'
                                : 'border border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                            } disabled:opacity-60`}
                          >
                            <X className="h-3.5 w-3.5" />
                            Dismiss Alert
                          </button>

                          <button
                            type="button"
                            disabled={isBusy}
                            onClick={() => {
                              setProposingId(isProposing ? null : item.id);
                              setCardErrors((prev) => ({ ...prev, [item.id]: null }));
                              if (!draftValues[item.id] && item.action_type === 'replace_value') {
                                setDraftValues((prev) => ({
                                  ...prev,
                                  [item.id]: item.proposed_value || '',
                                }));
                              }
                            }}
                            className="inline-flex items-center gap-1 rounded-lg border border-indigo-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-indigo-700 hover:bg-indigo-50 disabled:opacity-60"
                          >
                            <Edit3 className="h-3.5 w-3.5" />
                            Propose Correction
                          </button>

                          {item.status === 'correction_proposed' && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => runAction(item.id, 'approve_correction')}
                              className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700 disabled:opacity-60"
                            >
                              <Check className="h-3.5 w-3.5" />
                              Approve Correction
                            </button>
                          )}

                          {item.status === 'approved' && (
                            <button
                              type="button"
                              disabled={isBusy}
                              onClick={() => runApply(item.id)}
                              className="inline-flex items-center gap-1 rounded-lg bg-[#101828] px-3 py-1.5 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-60"
                            >
                              <FileCheck2 className="h-3.5 w-3.5 text-brand-400" />
                              {isBusy ? 'Applying...' : 'Apply Approved Correction'}
                            </button>
                          )}
                        </div>
                      )}
                    </div>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      )}

      {/* Bulk Confirmation Modal */}
      <ConfirmModal
        isOpen={Boolean(bulkConfirmAction)}
        variant={bulkConfirmAction === 'verify_keep' ? 'teal' : 'slate'}
        title={
          bulkConfirmAction === 'verify_keep'
            ? `Verify & Keep ${selectedVisibleIds.length} Selected Value(s)?`
            : `Dismiss ${selectedVisibleIds.length} Selected Alert(s)?`
        }
        description={
          bulkConfirmAction === 'verify_keep'
            ? `The ${selectedVisibleIds.length} selected anomalous value(s) will be marked as legitimate ('verified') and removed from pending review. Original dataset values will remain unchanged.`
            : `The ${selectedVisibleIds.length} selected anomaly alert(s) will be marked as false positives ('dismissed') and removed from pending review. No dataset rows or values will be deleted.`
        }
        confirmLabel={
          bulkConfirmAction === 'verify_keep'
            ? 'Verify & Keep Values'
            : 'Dismiss Selected Alerts'
        }
        loading={bulkLoading}
        onConfirm={handleConfirmBulkAction}
        onCancel={() => !bulkLoading && setBulkConfirmAction(null)}
      />
    </div>
  );
}
