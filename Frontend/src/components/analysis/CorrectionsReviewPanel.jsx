import React, { useMemo, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import {
  AlertTriangle,
  ArrowRight,
  Calculator,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronUp,
  Cpu,
  Download,
  FileCheck2,
  FileSearch,
  ShieldCheck,
  Sparkles,
  X,
} from 'lucide-react';
import { MotionButton } from '../common/MotionPrimitives';
import PostCorrectionValidationCard from './PostCorrectionValidationCard';
import { computeCategoryCounts } from '../../utils/suggestionStatus';

const STATUS_PILLS = {
  pending: 'bg-amber-50 text-amber-700 ring-amber-200',
  verified: 'bg-teal-50 text-teal-800 ring-teal-200',
  dismissed: 'bg-slate-100 text-slate-700 ring-slate-300',
  correction_proposed: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  approved: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  rejected: 'bg-rose-50 text-rose-700 ring-rose-200',
  applied: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
};

function formatRefKey(key) {
  return String(key)
    .replace(/_/g, ' ')
    .replace(/\b\w/g, (ch) => ch.toUpperCase());
}

function formatRefValue(val) {
  if (val === null || val === undefined) return '—';
  if (Array.isArray(val)) return val.join(', ');
  if (typeof val === 'object') {
    return Object.entries(val)
      .map(([k, v]) => `${k}: ${v}`)
      .join(' | ');
  }
  return String(val);
}

export default function CorrectionsReviewPanel({
  suggestions = [],
  cleanedExports = [],
  geminiUsed = false,
  geminiStatus = 'not_configured',
  onDecide,
  onBulkDecide,
  onApplyCorrections,
  onDownloadCleaned,
  onReanalyzeCleaned,
  applying = false,
  reanalyzing = false,
}) {
  const [statusFilter, setStatusFilter] = useState('all');
  const [categoryFilter, setCategoryFilter] = useState('all');
  const [severityFilter, setSeverityFilter] = useState('all');
  const [columnFilter, setColumnFilter] = useState('all');
  const [agentFilter, setAgentFilter] = useState('all');
  const [selectedIds, setSelectedIds] = useState([]);
  const [expandedIds, setExpandedIds] = useState([]);
  const [busyId, setBusyId] = useState(null);

  const uniqueColumns = useMemo(() => {
    const cols = new Set();
    suggestions.forEach((s) => {
      cols.add(s.target_column || '__FULL_ROW__');
    });
    return Array.from(cols);
  }, [suggestions]);

  const filtered = useMemo(() => {
    return suggestions.filter((s) => {
      if (statusFilter !== 'all' && s.status !== statusFilter) return false;
      if (categoryFilter !== 'all' && s.issue_category !== categoryFilter) return false;
      if (severityFilter !== 'all' && s.severity !== severityFilter) return false;
      if (columnFilter !== 'all') {
        const colKey = s.target_column || '__FULL_ROW__';
        if (colKey !== columnFilter) return false;
      }
      if (agentFilter !== 'all') {
        const derivedAgent =
          s.agent_source && s.agent_source !== 'data_correction'
            ? s.agent_source
            : s.issue_category === 'missing_value'
              ? 'missing_value'
              : s.issue_category === 'duplicate'
                ? 'duplicate'
                : s.issue_category === 'statistical_anomaly'
                  ? 'anomaly'
                  : 'data_correction';
        if (derivedAgent !== agentFilter && s.agent_source !== agentFilter) return false;
      }
      return true;
    });
  }, [suggestions, statusFilter, categoryFilter, severityFilter, columnFilter, agentFilter]);

  const counts = useMemo(() => computeCategoryCounts(suggestions), [suggestions]);

  const toggleSelect = (id) => {
    setSelectedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const toggleEvidence = (id) => {
    setExpandedIds((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : [...prev, id]
    );
  };

  const isBulkRestricted = (s) =>
    (s.issue_category === 'duplicate' &&
      (s.evidence?.duplicate_type || 'exact_duplicate') !== 'exact_duplicate') ||
    (s.issue_category === 'statistical_anomaly' && s.action_type === 'manual_review');

  const selectableIds = filtered
    .filter((s) => s.status !== 'applied' && !isBulkRestricted(s))
    .map((s) => s.id);
  const allSelected =
    selectableIds.length > 0 && selectableIds.every((id) => selectedIds.includes(id));

  const toggleSelectAll = () => {
    if (allSelected) {
      setSelectedIds([]);
    } else {
      setSelectedIds(selectableIds);
    }
  };

  const handleSingleDecision = async (id, decision) => {
    setBusyId(id);
    try {
      await onDecide(id, decision);
    } finally {
      setBusyId(null);
    }
  };

  const handleBulk = async (decision) => {
    if (selectedIds.length === 0) return;
    await onBulkDecide(selectedIds, decision);
    setSelectedIds([]);
  };

  return (
    <div className="space-y-5">
      {/* Header & Human-in-the-Loop Banner */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <h3 className="text-base font-bold text-[#101828]">
                Explainable Correction Recommendations
              </h3>
              {geminiUsed ? (
                <span className="inline-flex items-center gap-1 rounded-full border border-sky-200 bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
                  <Sparkles className="h-3 w-3 text-sky-500" />
                  Explanation Source: Gemini AI + Python Statistics
                </span>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-full border border-sky-200 bg-[#F5FAFF] px-2.5 py-0.5 text-[11px] font-semibold text-[#101828]">
                  <Cpu className="h-3 w-3 text-sky-600" />
                  Explanation Source: Python Rules
                  {geminiStatus === 'fallback_on_error' ? ' (Gemini Fallback)' : ''}
                </span>
              )}
            </div>
            <p className="mt-1.5 text-xs leading-relaxed text-ink-muted">
              Expand <strong>View Reasoning &amp; Evidence</strong> on any suggestion to inspect
              exact calculations, reference values, confidence, and manual review flags.
              Original files remain untouched until approved corrections are exported.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <MotionButton
              type="button"
              disabled={counts.approved === 0 || applying}
              onClick={onApplyCorrections}
              className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {applying ? (
                <>
                  <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  Generating Cleaned Dataset...
                </>
              ) : (
                <>
                  <FileCheck2 className="h-4 w-4 text-brand-400" />
                  Apply {counts.approved} Approved to Cleaned Export
                </>
              )}
            </MotionButton>
          </div>
        </div>

        {/* Status Summary & Filters */}
        <div className="mt-5 flex flex-wrap items-center justify-between gap-3 border-t border-sky-100 pt-4">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {[
              { key: 'all', label: `All (${counts.total})` },
              { key: 'pending', label: `Pending (${counts.pending})` },
              { key: 'verified', label: `Verified (${counts.verified})` },
              { key: 'dismissed', label: `Dismissed (${counts.dismissed})` },
              { key: 'correction_proposed', label: `Proposed (${counts.correction_proposed})` },
              { key: 'approved', label: `Approved (${counts.approved})` },
              { key: 'rejected', label: `Rejected (${counts.rejected})` },
              { key: 'applied', label: `Applied (${counts.applied})` },
            ].map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setStatusFilter(tab.key)}
                className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                  statusFilter === tab.key
                    ? 'bg-[#101828] text-white'
                    : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {selectedIds.length > 0 && (
            <div className="flex items-center gap-2">
              <span className="text-xs font-semibold text-ink-muted">
                {selectedIds.length} selected:
              </span>
              <button
                type="button"
                onClick={() => handleBulk('approved')}
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-700"
              >
                <CheckCheck className="h-3.5 w-3.5" />
                Approve Selected
              </button>
              <button
                type="button"
                onClick={() => handleBulk('rejected')}
                className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-semibold text-rose-600 hover:bg-rose-50"
              >
                <X className="h-3.5 w-3.5" />
                Reject Selected
              </button>
            </div>
          )}
        </div>

        {/* Multi-Dimension Consolidated Filters */}
        <div className="mt-4 grid grid-cols-1 gap-2.5 border-t border-sky-100 pt-4 sm:grid-cols-2 lg:grid-cols-5">
          <select
            aria-label="Filter by issue category"
            value={categoryFilter}
            onChange={(e) => setCategoryFilter(e.target.value)}
            className="rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] focus:border-sky-400 focus:outline-none"
          >
            <option value="all">All Categories</option>
            <option value="duplicate">Duplicate</option>
            <option value="missing_value">Missing Value</option>
            <option value="confirmed_rule_violation">Invalid Value</option>
            <option value="formatting_inconsistency">Inconsistency</option>
            <option value="statistical_anomaly">Statistical Anomaly</option>
          </select>

          <select
            aria-label="Filter by severity"
            value={severityFilter}
            onChange={(e) => setSeverityFilter(e.target.value)}
            className="rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] focus:border-sky-400 focus:outline-none"
          >
            <option value="all">All Severities</option>
            <option value="Critical">Critical</option>
            <option value="High">High</option>
            <option value="Medium">Medium</option>
            <option value="Low">Low</option>
          </select>

          <select
            aria-label="Filter by column"
            value={columnFilter}
            onChange={(e) => setColumnFilter(e.target.value)}
            className="rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] focus:border-sky-400 focus:outline-none"
          >
            <option value="all">All Columns</option>
            {uniqueColumns.map((colKey) => (
              <option key={colKey} value={colKey}>
                {colKey === '__FULL_ROW__' ? 'Full Row' : colKey}
              </option>
            ))}
          </select>

          <select
            aria-label="Filter by detection agent"
            value={agentFilter}
            onChange={(e) => setAgentFilter(e.target.value)}
            className="rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] focus:border-sky-400 focus:outline-none"
          >
            <option value="all">All Detection Agents</option>
            <option value="missing_value">Missing Value Agent</option>
            <option value="duplicate">Duplicate Detection Agent</option>
            <option value="anomaly">Anomaly Detection Agent</option>
            <option value="data_correction">Data Correction Agent</option>
          </select>

          <button
            type="button"
            onClick={() => {
              setStatusFilter('all');
              setCategoryFilter('all');
              setSeverityFilter('all');
              setColumnFilter('all');
              setAgentFilter('all');
            }}
            className="rounded-xl border border-sky-200 bg-white px-3 py-2 text-xs font-semibold text-sky-700 hover:bg-[#EAF6FF]"
          >
            Reset Filters
          </button>
        </div>
      </div>

      {/* Post-Correction Validation Report & Cleaned Exports */}
      {cleanedExports.length > 0 && (
        <PostCorrectionValidationCard
          cleanedExport={cleanedExports[0]}
          onDownloadCleaned={onDownloadCleaned}
          onReanalyzeCleaned={onReanalyzeCleaned}
          reanalyzing={reanalyzing}
        />
      )}

      {/* Suggestions Table + Expandable Evidence Drawer */}
      <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
        {filtered.length === 0 ? (
          <div className="px-6 py-12 text-center text-xs text-ink-subtle">
            No correction suggestions in this view.
          </div>
        ) : (
          <div className="custom-scrollbar overflow-x-auto">
            <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
              <thead className="bg-[#F5FAFF] text-ink-subtle">
                <tr>
                  <th className="px-4 py-3.5">
                    <input
                      type="checkbox"
                      checked={allSelected}
                      onChange={toggleSelectAll}
                      aria-label="Select all suggestions"
                      className="h-4 w-4 rounded border-sky-300 text-sky-600 focus:ring-brand-400"
                    />
                  </th>
                  <th className="px-4 py-3.5 font-semibold">Target</th>
                  <th className="px-4 py-3.5 font-semibold">Original &rarr; Proposed</th>
                  <th className="px-4 py-3.5 font-semibold">Strategy &amp; Explanation</th>
                  <th className="px-4 py-3.5 font-semibold">Status</th>
                  <th className="px-5 py-3.5 text-right font-semibold">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {filtered.map((s) => {
                  const isApplied = s.status === 'applied';
                  const isBusy = busyId === s.id;
                  const isExpanded = expandedIds.includes(s.id);
                  const evidence = s.evidence || null;
                  const sourceLabel =
                    evidence?.explanation_source ||
                    s.explanation_source ||
                    (s.ai_generated ? 'Gemini AI' : 'Python Rules');
                  const requiresManual = evidence?.requires_manual_review ?? true;

                  return (
                    <React.Fragment key={s.id}>
                      <tr className="align-top transition-colors hover:bg-[#F5FAFF]">
                        <td className="px-4 py-4">
                          <input
                            type="checkbox"
                            disabled={isApplied || isBulkRestricted(s)}
                            title={
                              isBulkRestricted(s)
                                ? 'Key-based, composite, and fuzzy duplicates require individual group review'
                                : undefined
                            }
                            checked={selectedIds.includes(s.id)}
                            onChange={() => toggleSelect(s.id)}
                            aria-label={`Select suggestion ${s.id}`}
                            className="h-4 w-4 rounded border-sky-300 text-sky-600 focus:ring-brand-400 disabled:opacity-40"
                          />
                        </td>
                        <td className="whitespace-nowrap px-4 py-4">
                          <p className="font-mono font-semibold text-[#101828]">
                            {s.target_column || 'Full Row'}
                          </p>
                          <p className="mt-0.5 text-[11px] text-ink-subtle">
                            {s.row_number ? `Row ${s.row_number}` : 'Column-wide'} &bull;{' '}
                            <span className="capitalize">{s.issue_category.replace('_', ' ')}</span>
                          </p>
                        </td>
                        <td className="px-4 py-4">
                          {s.action_type === 'manual_review' ? (
                            <span className="inline-flex items-center gap-1.5 rounded-lg border border-amber-200 bg-amber-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-800">
                              <AlertTriangle className="h-3.5 w-3.5" />
                              {s.original_value} &rarr; Manual Review Only
                            </span>
                          ) : s.action_type === 'preserve_missing' ? (
                            <span className="inline-flex items-center gap-1.5 rounded-lg border border-sky-200 bg-[#F4FAFF] px-2.5 py-1 font-mono text-[11px] font-semibold text-[#101828]">
                              <ShieldCheck className="h-3.5 w-3.5 text-sky-600" />
                              {s.original_value} &rarr; Preserve Missing
                            </span>
                          ) : (
                            <div className="flex flex-wrap items-center gap-2">
                              <span
                                className="max-w-[160px] truncate rounded-lg bg-rose-50 px-2.5 py-1 font-mono text-[11px] text-rose-700 ring-1 ring-rose-200/80"
                                title={s.original_value || ''}
                              >
                                {s.original_value || 'null'}
                              </span>
                              <ArrowRight className="h-3.5 w-3.5 shrink-0 text-sky-500" />
                              <span
                                className="max-w-[160px] truncate rounded-lg bg-emerald-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200/80"
                                title={s.proposed_value || ''}
                              >
                                {s.proposed_value}
                              </span>
                            </div>
                          )}
                        </td>
                        <td className="max-w-md px-4 py-4">
                          <div className="flex flex-wrap items-center gap-1.5">
                            <span className="font-semibold text-[#101828]">{s.strategy}</span>
                            <span
                              className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                                sourceLabel === 'Gemini AI'
                                  ? 'bg-[#EAF6FF] text-sky-700'
                                  : 'bg-slate-100 text-[#101828]'
                              }`}
                            >
                              {sourceLabel === 'Gemini AI' ? (
                                <Sparkles className="h-2.5 w-2.5 text-sky-500" />
                              ) : (
                                <Cpu className="h-2.5 w-2.5 text-slate-600" />
                              )}
                              {sourceLabel}
                            </span>
                          </div>
                          <p className="mt-1 leading-relaxed text-ink-muted">
                            {s.explanation}
                          </p>
                          <button
                            type="button"
                            onClick={() => toggleEvidence(s.id)}
                            className="mt-2 inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-[#F4FAFF] px-2.5 py-1 text-[11px] font-semibold text-sky-700 transition-colors hover:bg-[#EAF6FF]"
                          >
                            <FileSearch className="h-3 w-3" />
                            {isExpanded ? 'Hide Reasoning & Evidence' : 'View Reasoning & Evidence'}
                            {isExpanded ? (
                              <ChevronUp className="h-3 w-3" />
                            ) : (
                              <ChevronDown className="h-3 w-3" />
                            )}
                          </button>
                        </td>
                        <td className="whitespace-nowrap px-4 py-4">
                          <span
                            className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ring-1 ring-inset ${
                              STATUS_PILLS[s.status] || STATUS_PILLS.pending
                            }`}
                          >
                            {s.status.replace('_', ' ')}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-5 py-4 text-right">
                          {isApplied ? (
                            <span className="text-[11px] font-medium text-sky-700">
                              Exported
                            </span>
                          ) : s.issue_category === 'statistical_anomaly' &&
                            s.action_type === 'manual_review' ? (
                            <span className="text-[11px] font-medium text-ink-subtle">
                              Review in Anomalies Tab
                            </span>
                          ) : (
                            <div className="inline-flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={isBusy || s.status === 'approved'}
                                onClick={() => handleSingleDecision(s.id, 'approved')}
                                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                                  s.status === 'approved'
                                    ? 'bg-emerald-600 text-white'
                                    : 'border border-emerald-200 bg-white text-emerald-700 hover:bg-emerald-50'
                                } disabled:opacity-70`}
                              >
                                <Check className="h-3.5 w-3.5" />
                                Approve
                              </button>
                              <button
                                type="button"
                                disabled={isBusy || s.status === 'rejected'}
                                onClick={() => handleSingleDecision(s.id, 'rejected')}
                                className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                                  s.status === 'rejected'
                                    ? 'bg-rose-600 text-white'
                                    : 'border border-rose-200 bg-white text-rose-600 hover:bg-rose-50'
                                } disabled:opacity-70`}
                              >
                                <X className="h-3.5 w-3.5" />
                                Reject
                              </button>
                            </div>
                          )}
                        </td>
                      </tr>

                      {/* Expandable Reasoning & Evidence Panel */}
                      <AnimatePresence>
                        {isExpanded && (
                          <tr className="bg-[#F6FBFF]">
                            <td colSpan={6} className="px-6 py-4">
                              <motion.div
                                initial={{ opacity: 0, y: -4 }}
                                animate={{ opacity: 1, y: 0 }}
                                exit={{ opacity: 0, y: -4 }}
                                transition={{ duration: 0.18 }}
                                className="rounded-2xl border border-sky-200 bg-white p-5 shadow-sm"
                              >
                                <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 pb-3">
                                  <div className="flex items-center gap-2">
                                    <FileSearch className="h-4 w-4 text-sky-600" />
                                    <h4 className="text-xs font-bold uppercase tracking-wider text-[#101828]">
                                      Reasoning &amp; Evidence
                                    </h4>
                                  </div>
                                  <div className="flex flex-wrap items-center gap-2">
                                    <span
                                      className={`inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${
                                        requiresManual
                                          ? 'bg-amber-50 text-amber-800 ring-amber-200'
                                          : 'bg-[#EAF6FF] text-sky-700 ring-sky-200'
                                      }`}
                                    >
                                      {requiresManual ? (
                                        <>
                                          <AlertTriangle className="h-3 w-3" />
                                          Manual Review: Required
                                        </>
                                      ) : (
                                        <>
                                          <Check className="h-3 w-3" />
                                          Formatting Change (Verify Before Export)
                                        </>
                                      )}
                                    </span>
                                    <span className="inline-flex items-center gap-1 rounded-full border border-sky-200 bg-[#F4FAFF] px-2.5 py-0.5 text-[11px] font-semibold text-[#101828]">
                                      Source: {sourceLabel}
                                    </span>
                                  </div>
                                </div>

                                <div className="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-12">
                                  <div className="space-y-2.5 lg:col-span-6">
                                    <div>
                                      <p className="text-[11px] font-semibold text-ink-subtle">
                                        Detection Method
                                      </p>
                                      <p className="mt-0.5 text-xs font-semibold text-[#101828]">
                                        {evidence?.detection_method || 'Rule & Statistical Profiling'}
                                      </p>
                                    </div>
                                    <div>
                                      <p className="text-[11px] font-semibold text-ink-subtle">
                                        Rule / Strategy Applied
                                      </p>
                                      <p className="mt-0.5 text-xs font-medium text-[#101828]">
                                        {evidence?.rule_applied || s.strategy}
                                      </p>
                                    </div>
                                    {evidence?.calculation && (
                                      <div className="rounded-xl border border-sky-100 bg-[#F5FAFF] p-3">
                                        <p className="flex items-center gap-1.5 text-[11px] font-semibold text-sky-700">
                                          <Calculator className="h-3.5 w-3.5" />
                                          Statistical Calculation
                                        </p>
                                        <p className="mt-1 font-mono text-[11px] leading-relaxed text-[#101828]">
                                          {evidence.calculation}
                                        </p>
                                      </div>
                                    )}
                                    <div>
                                      <p className="text-[11px] font-semibold text-ink-subtle">
                                        Explanation
                                      </p>
                                      <p className="mt-0.5 text-xs leading-relaxed text-ink-muted">
                                        {evidence?.explanation || s.explanation}
                                      </p>
                                    </div>
                                  </div>

                                  <div className="space-y-3 lg:col-span-6">
                                    {evidence?.confidence !== null &&
                                      evidence?.confidence !== undefined && (
                                        <div className="rounded-xl border border-sky-100 bg-[#F9FCFF] p-3">
                                          <div className="flex items-center justify-between text-xs">
                                            <span className="font-semibold text-ink-subtle">
                                              Recommendation Confidence
                                            </span>
                                            <span className="font-mono font-bold text-[#101828]">
                                              {Math.round(evidence.confidence * 100)}%
                                            </span>
                                          </div>
                                          <div className="mt-1.5 h-1.5 w-full overflow-hidden rounded-full bg-[#EAF6FF]">
                                            <div
                                              className="h-full rounded-full bg-brand-400"
                                              style={{ width: `${Math.round(evidence.confidence * 100)}%` }}
                                            />
                                          </div>
                                          {evidence.confidence_rationale && (
                                            <p className="mt-1.5 text-[11px] text-ink-muted">
                                              {evidence.confidence_rationale}
                                            </p>
                                          )}
                                        </div>
                                      )}

                                    {evidence?.reference_values &&
                                      Object.keys(evidence.reference_values).length > 0 && (
                                        <div>
                                          <p className="text-[11px] font-semibold text-ink-subtle">
                                            Reference Values Used
                                          </p>
                                          <div className="mt-1.5 grid grid-cols-1 gap-1.5 sm:grid-cols-2">
                                            {Object.entries(evidence.reference_values).map(
                                              ([refKey, refVal]) => (
                                                <div
                                                  key={refKey}
                                                  className="rounded-lg border border-sky-100 bg-[#F6FBFF] px-2.5 py-1.5"
                                                >
                                                  <span className="block text-[10px] font-medium text-ink-subtle">
                                                    {formatRefKey(refKey)}
                                                  </span>
                                                  <span className="block truncate font-mono text-[11px] font-semibold text-[#101828]" title={formatRefValue(refVal)}>
                                                    {formatRefValue(refVal)}
                                                  </span>
                                                </div>
                                              )
                                            )}
                                          </div>
                                        </div>
                                      )}
                                  </div>
                                </div>
                              </motion.div>
                            </td>
                          </tr>
                        )}
                      </AnimatePresence>
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
