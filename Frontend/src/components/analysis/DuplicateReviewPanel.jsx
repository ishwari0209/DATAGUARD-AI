import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Check,
  CheckCheck,
  CopyCheck,
  Eye,
  GitMerge,
  KeyRound,
  Layers,
  RefreshCw,
  ShieldAlert,
  SlidersHorizontal,
  Sparkles,
  Trash2,
  X,
} from 'lucide-react';
import { computeCategoryCounts } from '../../utils/suggestionStatus';

const TYPE_META = {
  exact_duplicate: {
    label: 'Exact Duplicate',
    badge: 'bg-[#EAF6FF] text-sky-800 ring-sky-200',
  },
  key_based_duplicate: {
    label: 'Key-Based Duplicate',
    badge: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  },
  near_duplicate: {
    label: 'Near-Duplicate (Fuzzy)',
    badge: 'bg-amber-50 text-amber-800 ring-amber-200',
  },
  composite_key_duplicate: {
    label: 'Composite-Key Duplicate',
    badge: 'bg-violet-50 text-violet-800 ring-violet-200',
  },
};

const STATUS_BADGE = {
  pending: 'bg-amber-50 text-amber-700 ring-amber-200',
  approved: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  rejected: 'bg-rose-50 text-rose-700 ring-rose-200',
  applied: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
};

export default function DuplicateReviewPanel({
  suggestions = [],
  duplicateOverview = {},
  latestValidationReport = null,
  latestCleanedExportId = null,
  onDuplicateAction,
  onRescanDuplicates,
  onBulkDecide,
  onReanalyzeCleaned,
  reanalyzing = false,
}) {
  const availableColumns = useMemo(
    () => duplicateOverview?.available_columns || [],
    [duplicateOverview]
  );

  const [selectedKeyCols, setSelectedKeyCols] = useState(
    duplicateOverview?.checked_key_columns || []
  );
  const [selectedCompositeCols, setSelectedCompositeCols] = useState(
    (duplicateOverview?.checked_composite_columns &&
      duplicateOverview.checked_composite_columns[0]) ||
      []
  );
  const [thresholdPct, setThresholdPct] = useState(
    Math.round((duplicateOverview?.similarity_threshold ?? 0.85) * 100)
  );
  const [rescanning, setRescanning] = useState(false);
  const [busyGroup, setBusyGroup] = useState(null);
  const [primarySelections, setPrimarySelections] = useState({});
  const [typeFilter, setTypeFilter] = useState('all');

  useEffect(() => {
    if (duplicateOverview?.checked_key_columns) {
      setSelectedKeyCols(duplicateOverview.checked_key_columns);
    }
    if (duplicateOverview?.similarity_threshold) {
      setThresholdPct(Math.round(duplicateOverview.similarity_threshold * 100));
    }
  }, [duplicateOverview]);

  const dupSuggestions = useMemo(
    () => suggestions.filter((s) => s.issue_category === 'duplicate'),
    [suggestions]
  );

  const groups = useMemo(() => {
    return dupSuggestions.map((s) => {
      const ev = s.evidence || {};
      const ref = ev.reference_values || {};
      const dupType = ev.duplicate_type || ref.duplicate_type || 'exact_duplicate';
      const groupId = ev.group_id || ref.group_id || `DUP-${s.id}`;
      const rowNumbers = ev.row_numbers || ref.row_numbers || (s.row_number ? [s.row_number] : []);
      const primaryRow = ev.primary_row || ref.primary_row || rowNumbers[0];
      const matchingCols = ev.matching_columns || ref.matching_columns || [];
      const conflictingCols = ev.conflicting_columns || ref.conflicting_columns || [];
      const similarityScore =
        ev.similarity_score !== undefined && ev.similarity_score !== null
          ? ev.similarity_score
          : ref.similarity_score ?? 1.0;
      const records = ev.records || [];
      const mergedPreview = ev.merged_preview || null;
      const canSafeMerge =
        ev.can_safe_merge !== undefined
          ? Boolean(ev.can_safe_merge)
          : conflictingCols.length === 0;

      return {
        suggestion: s,
        id: s.id,
        groupId,
        dupType,
        rowNumbers,
        primaryRow,
        matchingCols,
        matchingValues: ev.matching_values || ref.matching_values || {},
        conflictingCols,
        conflictDetails: ev.conflict_details || ref.conflict_details || {},
        similarityScore,
        detectionMethod: ev.detection_method || s.strategy,
        reason: ev.explanation || s.explanation,
        requiresManualReview: Boolean(ev.requires_manual_review ?? true),
        records,
        mergedPreview,
        canSafeMerge,
        status: s.status,
        actionType: s.action_type,
        strategy: s.strategy,
      };
    });
  }, [dupSuggestions]);

  const dupValidation = latestValidationReport?.duplicate_validation || null;

  const counts = useMemo(() => {
    const exactGroups = groups.filter((g) => g.dupType === 'exact_duplicate');
    const keyGroups = groups.filter((g) => g.dupType === 'key_based_duplicate');
    const nearGroups = groups.filter((g) => g.dupType === 'near_duplicate');
    const compGroups = groups.filter((g) => g.dupType === 'composite_key_duplicate');
    const safeExactApproveIds = exactGroups
      .filter((g) => g.status === 'pending' || g.status === 'rejected')
      .map((g) => g.id);
    const statusCounts = computeCategoryCounts(dupSuggestions);

    const redundantRowsFor = (list) =>
      list.reduce(
        (acc, g) => acc + Math.max(1, (g.rowNumbers?.length || 1) - 1),
        0
      );
    const involvedRowsFor = (list) =>
      list.reduce((acc, g) => acc + (g.rowNumbers?.length || 0), 0);

    const actionableGroupsList = groups.filter(
      (g) => !['applied', 'rejected', 'dismissed', 'verified', 'resolved'].includes(String(g.status || '').toLowerCase())
    );
    const resolvedGroupsList = groups.filter((g) => g.status === 'applied');
    const cleanedUnresolvedList = dupValidation?.unresolved_duplicate_groups || [];

    const hasCleanedValidation = Boolean(dupValidation);
    const exactGroupCount = hasCleanedValidation
      ? Number(dupValidation.remaining_exact_duplicate_groups || 0)
      : duplicateOverview?.exact_duplicate_groups ?? exactGroups.length;
    const exactRowCount = hasCleanedValidation
      ? Number(dupValidation.remaining_exact_duplicate_rows || 0)
      : duplicateOverview?.exact_duplicate_count ?? redundantRowsFor(exactGroups);
    const keyGroupCount = hasCleanedValidation
      ? Number(dupValidation.remaining_key_duplicate_groups || 0)
      : duplicateOverview?.key_duplicate_count ?? keyGroups.length;
    const nearGroupCount = hasCleanedValidation
      ? Number(dupValidation.remaining_near_duplicate_groups || 0)
      : duplicateOverview?.near_duplicate_count ?? nearGroups.length;
    const compGroupCount = hasCleanedValidation
      ? Number(dupValidation.remaining_composite_duplicate_groups || 0)
      : duplicateOverview?.composite_duplicate_count ?? compGroups.length;

    const unresolvedGroupCount = hasCleanedValidation
      ? Math.max(statusCounts.actionable, Number(dupValidation.remaining_unresolved_groups || 0))
      : statusCounts.actionable;
    const unresolvedRedundantRows = hasCleanedValidation
      ? Math.max(
          redundantRowsFor(actionableGroupsList),
          Number(dupValidation.remaining_exact_duplicate_rows || 0)
        )
      : redundantRowsFor(actionableGroupsList);

    return {
      total: groups.length,
      actionable: unresolvedGroupCount,
      actionableRows: unresolvedRedundantRows,
      pending: statusCounts.pending,
      approved: statusCounts.approved,
      applied: statusCounts.applied,
      dismissed: statusCounts.rejected + statusCounts.dismissed,
      resolvedRows: hasCleanedValidation
        ? Number(dupValidation.resolved_duplicate_rows || 0)
        : redundantRowsFor(resolvedGroupsList),
      keptGroups: hasCleanedValidation
        ? Number(dupValidation.kept_duplicate_groups || 0)
        : groups.filter((g) => g.actionType === 'keep_all' && g.status === 'applied').length,
      exactGroups: exactGroupCount,
      exactRows: exactRowCount,
      keyGroups: keyGroupCount,
      keyRows: involvedRowsFor(keyGroups),
      nearGroups: nearGroupCount,
      nearRows: involvedRowsFor(nearGroups),
      compositeGroups: compGroupCount,
      compositeRows: involvedRowsFor(compGroups),
      cleanedUnresolvedList,
      safeExactApproveIds,
    };
  }, [groups, dupSuggestions, duplicateOverview, dupValidation]);

  const filteredGroups = useMemo(() => {
    if (typeFilter === 'all') return groups;
    return groups.filter((g) => g.dupType === typeFilter);
  }, [groups, typeFilter]);

  const toggleCol = (list, setter, col) => {
    setter(list.includes(col) ? list.filter((c) => c !== col) : [...list, col]);
  };

  const handleRescan = async () => {
    if (!onRescanDuplicates) return;
    setRescanning(true);
    try {
      await onRescanDuplicates({
        keyColumns: selectedKeyCols.length > 0 ? selectedKeyCols : null,
        compositeKeyColumns: selectedCompositeCols.length >= 2 ? selectedCompositeCols : null,
        similarityThreshold: Number((thresholdPct / 100).toFixed(2)),
      });
    } finally {
      setRescanning(false);
    }
  };

  const handleAction = async (group, action) => {
    if (!onDuplicateAction) return;
    const chosenPrimary = primarySelections[group.groupId] || group.primaryRow;
    setBusyGroup(group.groupId);
    try {
      await onDuplicateAction(group.groupId, action, chosenPrimary);
    } finally {
      setBusyGroup(null);
    }
  };

  const handleBulkExactApprove = async () => {
    if (!onBulkDecide || counts.safeExactApproveIds.length === 0) return;
    await onBulkDecide(counts.safeExactApproveIds, 'approved');
  };

  return (
    <div className="space-y-6">
      {/* Top 5 KPI Cards — Groups vs Rows explicitly separated */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-5">
        {[
          {
            label: 'Unresolved Duplicate Groups',
            value: counts.actionable,
            subtitle: `${counts.actionableRows} redundant row(s) • ${counts.applied} resolved (${counts.resolvedRows} rows) • ${counts.dismissed} dismissed`,
            accent: 'text-[#101828]',
          },
          {
            label: 'Exact Duplicate Groups',
            value: counts.exactGroups,
            subtitle: `${counts.exactRows} redundant duplicate row(s)`,
            accent: 'text-sky-700',
          },
          {
            label: 'Key-Based Groups',
            value: counts.keyGroups,
            subtitle: `${counts.keyRows} row(s) in key groups`,
            accent: 'text-indigo-700',
          },
          {
            label: 'Near-Duplicates (Fuzzy)',
            value: counts.nearGroups,
            subtitle: `${counts.nearRows} row(s) in fuzzy groups`,
            accent: 'text-amber-700',
          },
          {
            label: 'Composite-Key Groups',
            value: counts.compositeGroups,
            subtitle: `${counts.compositeRows} row(s) in composite groups`,
            accent: 'text-violet-700',
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
          >
            <p className="text-[11px] font-semibold text-ink-subtle">{card.label}</p>
            <p className={`mt-1 font-mono text-2xl font-bold ${card.accent}`}>{card.value}</p>
            {card.subtitle && (
              <p className="mt-1 text-[10px] text-ink-muted">{card.subtitle}</p>
            )}
          </div>
        ))}
      </div>

      {/* Synchronized Post-Correction Duplicate Validation Banner */}
      {dupValidation && (
        <div
          data-testid="duplicate-validation-sync"
          className="flex flex-col gap-3 rounded-2xl border border-sky-200/80 bg-[#F5FAFF] p-4 sm:flex-row sm:items-center sm:justify-between"
        >
          <div className="space-y-1 text-xs">
            <p className="font-bold text-[#101828]">
              Post-Correction Cleaned Dataset Duplicate Status ({latestValidationReport?.dataset_version || 'Cleaned'})
            </p>
            <p className="text-ink-muted">
              Resolved: <strong>{dupValidation.resolved_duplicate_groups ?? 0}</strong> group(s) ({dupValidation.resolved_duplicate_rows ?? 0} row(s) removed)
              {' '}• Kept: <strong>{dupValidation.kept_duplicate_groups ?? 0}</strong>
              {' '}• Dismissed: <strong>{dupValidation.dismissed_duplicate_groups ?? 0}</strong>
              {' '}• Remaining on Cleaned Dataset: <strong>{dupValidation.remaining_unresolved_groups ?? 0}</strong> group(s) ({dupValidation.remaining_exact_duplicate_rows ?? 0} exact duplicate row(s))
            </p>
          </div>
          {counts.cleanedUnresolvedList.length > 0 && typeof onReanalyzeCleaned === 'function' && (
            <button
              type="button"
              disabled={reanalyzing}
              onClick={() => onReanalyzeCleaned(latestCleanedExportId)}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-[#101828] px-3.5 py-2 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 text-brand-400 ${reanalyzing ? 'animate-spin' : ''}`} />
              {reanalyzing ? 'Starting Re-analysis...' : 'Re-analyze Cleaned Dataset'}
            </button>
          )}
        </div>
      )}

      {/* Unresolved duplicates present on cleaned dataset before re-analysis */}
      {counts.cleanedUnresolvedList.length > 0 &&
        groups.every((g) => ['applied', 'rejected', 'dismissed', 'verified', 'resolved'].includes(String(g.status || '').toLowerCase())) && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-5 space-y-3">
            <div className="flex items-center gap-2 text-xs font-bold text-amber-900">
              <AlertTriangle className="h-4 w-4 text-amber-600" />
              Unresolved Duplicates Remaining in Cleaned Dataset ({counts.cleanedUnresolvedList.length} group(s))
            </div>
            <div className="space-y-2">
              {counts.cleanedUnresolvedList.map((ug) => (
                <div
                  key={ug.group_id || (ug.row_numbers || []).join('-')}
                  className="rounded-xl border border-amber-200/80 bg-white p-3 text-xs"
                >
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono font-bold text-[#101828]">{ug.group_id}</span>
                    <span className="rounded-full bg-amber-100 px-2 py-0.5 text-[11px] font-semibold text-amber-800">
                      {ug.duplicate_type}
                    </span>
                    <span className="text-ink-muted">
                      Rows: {(ug.row_numbers || []).join(', ')} ({Math.max(0, (ug.row_numbers || []).length - 1)} redundant row(s))
                    </span>
                  </div>
                  {ug.reason && <p className="mt-1 text-ink-muted">{ug.reason}</p>}
                </div>
              ))}
            </div>
          </div>
        )}

      {/* Configurable Key / Composite / RapidFuzz Threshold Toolbar */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
        <div className="flex flex-col gap-3 lg:flex-row lg:items-center lg:justify-between">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Configurable 4-Layer Duplicate Engine
            </div>
            <h3 className="mt-2 text-base font-bold text-[#101828]">
              Key Columns, Composite Keys &amp; RapidFuzz Threshold
            </h3>
            <p className="mt-0.5 text-xs text-ink-muted">
              Customize key columns, multi-column composite keys, or fuzzy similarity threshold and
              re-scan safely without modifying the original dataset.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {counts.safeExactApproveIds.length > 0 && (
              <button
                type="button"
                onClick={handleBulkExactApprove}
                className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700"
              >
                <CheckCheck className="h-3.5 w-3.5" />
                Bulk Approve Safe Exact ({counts.safeExactApproveIds.length})
              </button>
            )}
            <button
              type="button"
              disabled={rescanning}
              onClick={handleRescan}
              className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 text-brand-400 ${rescanning ? 'animate-spin' : ''}`} />
              {rescanning ? 'Re-scanning...' : 'Re-scan Duplicates'}
            </button>
          </div>
        </div>

        {availableColumns.length > 0 && (
          <div className="mt-5 grid grid-cols-1 gap-4 border-t border-sky-100 pt-4 lg:grid-cols-12">
            {/* Key Columns Selector */}
            <div className="lg:col-span-5">
              <p className="flex items-center gap-1.5 text-xs font-bold text-[#101828]">
                <KeyRound className="h-3.5 w-3.5 text-sky-600" />
                Key Columns (ID, Email, Phone, Order ID)
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {availableColumns.map((col) => {
                  const active = selectedKeyCols.includes(col);
                  return (
                    <button
                      key={`key-${col}`}
                      type="button"
                      onClick={() => toggleCol(selectedKeyCols, setSelectedKeyCols, col)}
                      className={`rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
                        active
                          ? 'bg-[#101828] text-white'
                          : 'border border-sky-200 bg-[#F5FAFF] text-[#101828] hover:bg-[#EAF6FF]'
                      }`}
                    >
                      {col}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Composite Key Columns Selector */}
            <div className="lg:col-span-4">
              <p className="flex items-center gap-1.5 text-xs font-bold text-[#101828]">
                <Layers className="h-3.5 w-3.5 text-violet-600" />
                Composite Key (Select 2+ Columns)
              </p>
              <div className="mt-2 flex flex-wrap gap-1.5">
                {availableColumns.map((col) => {
                  const active = selectedCompositeCols.includes(col);
                  return (
                    <button
                      key={`comp-${col}`}
                      type="button"
                      onClick={() => toggleCol(selectedCompositeCols, setSelectedCompositeCols, col)}
                      className={`rounded-lg px-2.5 py-1 font-mono text-[11px] font-semibold transition-colors ${
                        active
                          ? 'bg-violet-700 text-white'
                          : 'border border-sky-200 bg-[#F5FAFF] text-[#101828] hover:bg-[#EAF6FF]'
                      }`}
                    >
                      {col}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Similarity Threshold Slider */}
            <div className="lg:col-span-3">
              <div className="flex items-center justify-between text-xs">
                <span className="flex items-center gap-1.5 font-bold text-[#101828]">
                  <Sparkles className="h-3.5 w-3.5 text-amber-600" />
                  Fuzzy Threshold
                </span>
                <span className="font-mono font-bold text-sky-700">{thresholdPct}%</span>
              </div>
              <input
                type="range"
                min={55}
                max={98}
                step={1}
                value={thresholdPct}
                onChange={(e) => setThresholdPct(Number(e.target.value))}
                className="mt-3 w-full accent-sky-600"
              />
              <p className="mt-1 text-[11px] text-ink-subtle">
                RapidFuzz multi-field match threshold (55%–98%).
              </p>
            </div>
          </div>
        )}

        {/* Filter Chips */}
        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-sky-100 pt-3 text-xs">
          {[
            { key: 'all', label: `All Groups (${groups.length})` },
            { key: 'exact_duplicate', label: 'Exact Duplicates' },
            { key: 'key_based_duplicate', label: 'Key-Based' },
            { key: 'near_duplicate', label: 'Near-Duplicates' },
            { key: 'composite_key_duplicate', label: 'Composite Key' },
          ].map((tab) => (
            <button
              key={tab.key}
              type="button"
              onClick={() => setTypeFilter(tab.key)}
              className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                typeFilter === tab.key
                  ? 'bg-[#101828] text-white'
                  : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {/* Duplicate Group Cards */}
      {filteredGroups.length === 0 ? (
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-10 text-center shadow-card">
          <CopyCheck className="mx-auto h-8 w-8 text-sky-600" />
          <p className="mt-2 text-sm font-bold text-[#101828]">No Duplicate Groups in This Filter</p>
          <p className="mt-1 text-xs text-ink-muted">
            Adjust key columns, composite keys, or fuzzy similarity threshold above and re-scan if
            you want to inspect stricter criteria.
          </p>
        </div>
      ) : (
        <div className="space-y-4">
          {filteredGroups.map((g) => {
            const meta = TYPE_META[g.dupType] || TYPE_META.exact_duplicate;
            const isApplied = g.status === 'applied';
            const isBusy = busyGroup === g.groupId;
            const activePrimary = primarySelections[g.groupId] || g.primaryRow;
            const colNames =
              g.records.length > 0 ? Object.keys(g.records[0].data || {}) : [];

            return (
              <div
                key={g.groupId}
                className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card"
              >
                {/* Group Header */}
                <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-start">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-xs font-bold text-[#101828]">
                        {g.groupId}
                      </span>
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${meta.badge}`}
                      >
                        {meta.label}
                      </span>
                      <span className="inline-flex items-center rounded-full border border-sky-200 bg-[#F4FAFF] px-2.5 py-0.5 font-mono text-[11px] font-bold text-sky-700">
                        Similarity: {Math.round(Number(g.similarityScore) * 100)}%
                      </span>
                      {g.conflictingCols.length > 0 && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700 ring-1 ring-rose-200">
                          <AlertTriangle className="h-3 w-3" />
                          Conflicts: {g.conflictingCols.join(', ')}
                        </span>
                      )}
                      {g.requiresManualReview && (
                        <span className="inline-flex items-center gap-1 rounded-full bg-amber-50 px-2.5 py-0.5 text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                          <ShieldAlert className="h-3 w-3" />
                          Human Review Required
                        </span>
                      )}
                    </div>
                    <p className="mt-2 text-xs leading-relaxed text-[#101828]">{g.reason}</p>
                    <p className="mt-1 text-[11px] text-ink-muted">
                      Detection: <span className="font-semibold">{g.detectionMethod}</span> &bull;
                      Matching Columns:{' '}
                      <span className="font-mono font-semibold">
                        {g.matchingCols.join(', ') || 'All Columns'}
                      </span>{' '}
                      &bull; Rows:{' '}
                      <span className="font-mono font-semibold">{g.rowNumbers.join(', ')}</span>
                    </p>
                  </div>

                  <span
                    className={`inline-flex shrink-0 rounded-full px-3 py-1 text-[11px] font-semibold capitalize ring-1 ring-inset ${
                      STATUS_BADGE[g.status] || STATUS_BADGE.pending
                    }`}
                  >
                    {g.status} &bull; {g.actionType.replace(/_/g, ' ')}
                  </span>
                </div>

                {/* Record Side-by-Side Comparison Table */}
                {g.records.length > 0 && colNames.length > 0 && (
                  <div className="custom-scrollbar mt-4 overflow-x-auto rounded-xl border border-sky-100">
                    <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                      <thead className="bg-[#F5FAFF] text-ink-subtle">
                        <tr>
                          <th className="whitespace-nowrap px-3 py-2.5 font-semibold">Surviving Row</th>
                          <th className="whitespace-nowrap px-3 py-2.5 font-semibold">Row #</th>
                          <th className="whitespace-nowrap px-3 py-2.5 font-semibold">Complete</th>
                          {colNames.map((col) => {
                            const isConflict = g.conflictingCols.includes(col);
                            const isMatch = g.matchingCols.includes(col);
                            return (
                              <th
                                key={col}
                                className={`whitespace-nowrap px-3 py-2.5 font-mono text-[11px] font-bold ${
                                  isConflict
                                    ? 'bg-rose-50 text-rose-800'
                                    : isMatch
                                      ? 'bg-[#EAF6FF] text-sky-900'
                                      : 'text-[#101828]'
                                }`}
                              >
                                {col}
                                {isConflict ? ' (Conflict)' : isMatch ? ' (Match)' : ''}
                              </th>
                            );
                          })}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-sky-50 bg-white">
                        {g.records.map((rec) => {
                          const isPrimary = activePrimary === rec.row_number;
                          return (
                            <tr
                              key={rec.row_number}
                              className={isPrimary ? 'bg-[#F8FBFF]' : 'bg-white'}
                            >
                              <td className="whitespace-nowrap px-3 py-2.5">
                                <input
                                  type="radio"
                                  name={`primary-${g.groupId}`}
                                  disabled={isApplied}
                                  checked={isPrimary}
                                  onChange={() =>
                                    setPrimarySelections((prev) => ({
                                      ...prev,
                                      [g.groupId]: rec.row_number,
                                    }))
                                  }
                                  className="h-3.5 w-3.5 accent-sky-600"
                                />
                              </td>
                              <td className="whitespace-nowrap px-3 py-2.5 font-mono font-bold text-[#101828]">
                                Row {rec.row_number}
                                {isPrimary && (
                                  <span className="ml-1.5 rounded bg-sky-100 px-1.5 py-0.5 text-[10px] font-semibold text-sky-800">
                                    Keep
                                  </span>
                                )}
                              </td>
                              <td className="whitespace-nowrap px-3 py-2.5 font-mono text-[11px] text-ink-muted">
                                {rec.completeness}%
                              </td>
                              {colNames.map((col) => {
                                const val = rec.data[col];
                                const isConflict = g.conflictingCols.includes(col);
                                const isMatch = g.matchingCols.includes(col);
                                return (
                                  <td
                                    key={col}
                                    className={`max-w-[180px] truncate px-3 py-2.5 font-mono text-[11px] ${
                                      isConflict
                                        ? 'bg-rose-50/40 font-semibold text-rose-800'
                                        : isMatch
                                          ? 'bg-[#F4FAFF]/60 font-medium text-[#101828]'
                                          : 'text-ink-muted'
                                    }`}
                                    title={val === null || val === undefined ? 'null' : String(val)}
                                  >
                                    {val === null || val === undefined || val === '' ? (
                                      <span className="italic text-slate-400">null</span>
                                    ) : (
                                      String(val)
                                    )}
                                  </td>
                                );
                              })}
                            </tr>
                          );
                        })}
                        {g.mergedPreview && (
                          <tr className="bg-emerald-50/40 font-medium">
                            <td colSpan={3} className="px-3 py-2 text-[11px] font-bold text-emerald-800">
                              {g.canSafeMerge ? 'Safe Merge Preview' : 'Preview (Conflicts Locked)'}
                            </td>
                            {colNames.map((col) => (
                              <td
                                key={`m-${col}`}
                                className="max-w-[180px] truncate px-3 py-2 font-mono text-[11px] text-emerald-900"
                              >
                                {g.conflictingCols.includes(col) ? (
                                  <span className="text-rose-700">[Manual Resolve Required]</span>
                                ) : g.mergedPreview[col] === null || g.mergedPreview[col] === undefined ? (
                                  <span className="italic text-slate-400">null</span>
                                ) : (
                                  String(g.mergedPreview[col])
                                )}
                              </td>
                            ))}
                          </tr>
                        )}
                      </tbody>
                    </table>
                  </div>
                )}

                {/* Per-Group Action Buttons */}
                {!isApplied && (
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-sky-100 pt-3">
                    <span className="text-[11px] text-ink-subtle">
                      Choose resolution for {g.groupId} (primary: Row {activePrimary}):
                    </span>
                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleAction(g, 'keep_one_remove_duplicates')}
                        className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-[#F4FAFF] px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF] disabled:opacity-60"
                      >
                        <Trash2 className="h-3.5 w-3.5 text-sky-700" />
                        Keep Row {activePrimary} &amp; Remove Copies
                      </button>

                      {g.dupType !== 'exact_duplicate' && (
                        <button
                          type="button"
                          disabled={isBusy || !g.canSafeMerge}
                          title={
                            g.canSafeMerge
                              ? 'Merge non-conflicting complementary fields cleanly'
                              : `Auto-merge disabled due to conflicting columns: ${g.conflictingCols.join(', ')}`
                          }
                          onClick={() => handleAction(g, 'merge_records')}
                          className="inline-flex items-center gap-1 rounded-lg border border-emerald-200 bg-white px-3 py-1.5 text-xs font-semibold text-emerald-700 hover:bg-emerald-50 disabled:cursor-not-allowed disabled:opacity-50"
                        >
                          <GitMerge className="h-3.5 w-3.5" />
                          Merge Records
                        </button>
                      )}

                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleAction(g, 'keep_all')}
                        className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] hover:bg-[#F5FAFF] disabled:opacity-60"
                      >
                        <Check className="h-3.5 w-3.5 text-sky-600" />
                        Keep All
                      </button>

                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleAction(g, 'mark_not_duplicate')}
                        className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-3 py-1.5 text-xs font-semibold text-rose-600 hover:bg-rose-50 disabled:opacity-60"
                      >
                        <X className="h-3.5 w-3.5" />
                        Not Duplicate (Reject)
                      </button>

                      <button
                        type="button"
                        disabled={isBusy}
                        onClick={() => handleAction(g, 'manual_review')}
                        className="inline-flex items-center gap-1 rounded-lg border border-amber-200 bg-amber-50/70 px-3 py-1.5 text-xs font-semibold text-amber-800 hover:bg-amber-100/70 disabled:opacity-60"
                      >
                        <Eye className="h-3.5 w-3.5" />
                        Review Manually
                      </button>
                    </div>
                  </div>
                )}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
