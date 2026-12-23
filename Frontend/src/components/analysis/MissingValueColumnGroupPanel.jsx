import React, { useMemo, useState } from 'react';
import {
  CheckCheck,
  ChevronDown,
  ChevronUp,
  Columns3,
  Layers,
  ShieldAlert,
  SlidersHorizontal,
  X,
} from 'lucide-react';

const SEMANTIC_BADGE_STYLES = {
  Numerical: 'bg-[#EAF6FF] text-sky-800 ring-sky-200',
  Categorical: 'bg-indigo-50 text-indigo-800 ring-indigo-200',
  'Date / DateTime': 'bg-violet-50 text-violet-800 ring-violet-200',
  'Identifier (ID)': 'bg-amber-50 text-amber-800 ring-amber-200',
  'Email / Phone': 'bg-rose-50 text-rose-800 ring-rose-200',
  Boolean: 'bg-emerald-50 text-emerald-800 ring-emerald-200',
  'Free-text': 'bg-slate-100 text-[#101828] ring-slate-200',
};

export default function MissingValueColumnGroupPanel({
  suggestions = [],
  onBulkDecide,
  onChangeMissingMethod,
}) {
  const [changingCol, setChangingCol] = useState(null);
  const [busyCol, setBusyCol] = useState(null);
  const [expandedCols, setExpandedCols] = useState([]);

  const groupedColumns = useMemo(() => {
    const map = new Map();
    suggestions
      .filter((s) => s.issue_category === 'missing_value' && s.target_column)
      .forEach((s) => {
        if (!map.has(s.target_column)) {
          map.set(s.target_column, []);
        }
        map.get(s.target_column).push(s);
      });

    return Array.from(map.entries()).map(([colName, items]) => {
      const first = items[0];
      const ev = first.evidence || {};
      const ref = ev.reference_values || {};
      const semanticType = ev.semantic_type || ref.semantic_type || 'Categorical';
      const missingCount = ref.missing_count ?? items.length;
      const missingPct = ref.missing_percentage ?? null;
      const methodKey = ev.method_key || '';
      const availableMethods = Array.isArray(ev.available_methods) ? ev.available_methods : [];
      const distinctProposed = Array.from(new Set(items.map((i) => i.proposed_value).filter(Boolean)));
      const modifiableIds = items.filter((i) => i.status !== 'applied').map((i) => i.id);
      const approvedCount = items.filter((i) => i.status === 'approved').length;
      const rejectedCount = items.filter((i) => i.status === 'rejected').length;
      const appliedCount = items.filter((i) => i.status === 'applied').length;
      const pendingCount = items.filter((i) => i.status === 'pending').length;

      return {
        columnName: colName,
        items,
        semanticType,
        missingCount,
        missingPct,
        strategy: first.strategy,
        methodKey,
        actionType: first.action_type,
        explanation: ev.explanation || first.explanation,
        calculation: ev.calculation,
        confidence: ev.confidence,
        availableMethods,
        distinctProposed,
        modifiableIds,
        approvedCount,
        rejectedCount,
        appliedCount,
        pendingCount,
      };
    });
  }, [suggestions]);

  if (groupedColumns.length === 0) {
    return null;
  }

  const toggleExpand = (colName) => {
    setExpandedCols((prev) =>
      prev.includes(colName) ? prev.filter((c) => c !== colName) : [...prev, colName]
    );
  };

  const handleMethodSelect = async (colName, nextKey) => {
    if (!onChangeMissingMethod) return;
    setChangingCol(colName);
    try {
      await onChangeMissingMethod(colName, nextKey);
    } finally {
      setChangingCol(null);
    }
  };

  const handleColumnBulk = async (colName, ids, decision) => {
    if (!onBulkDecide || ids.length === 0) return;
    setBusyCol(colName);
    try {
      await onBulkDecide(ids, decision);
    } finally {
      setBusyCol(null);
    }
  };

  return (
    <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
      <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
        <div>
          <div className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
            <Columns3 className="h-3.5 w-3.5" />
            Column-Wise Intelligent Missing Value Handling
          </div>
          <h3 className="mt-2 text-base font-bold text-[#101828]">
            Missing-Value Recommendations Grouped by Column
          </h3>
          <p className="mt-0.5 text-xs text-ink-muted">
            Each column is classified semantically to choose the safest strategy. You can switch
            methods or approve/reject per column before applying corrections.
          </p>
        </div>
        <span className="inline-flex items-center gap-1.5 self-start rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 text-xs font-semibold text-[#101828]">
          <Layers className="h-3.5 w-3.5 text-sky-600" />
          {groupedColumns.length} Column{groupedColumns.length === 1 ? '' : 's'} with Missing Data
        </span>
      </div>

      <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-2">
        {groupedColumns.map((col) => {
          const isAllApplied = col.appliedCount === col.items.length;
          const isAllApproved = col.approvedCount === col.items.length;
          const isChanging = changingCol === col.columnName;
          const isBusy = busyCol === col.columnName;
          const isExpanded = expandedCols.includes(col.columnName);
          const badgeClass =
            SEMANTIC_BADGE_STYLES[col.semanticType] || 'bg-slate-100 text-[#101828] ring-slate-200';

          const proposedSummary =
            col.distinctProposed.length === 1
              ? col.distinctProposed[0]
              : col.distinctProposed.slice(0, 3).join(', ') +
                (col.distinctProposed.length > 3 ? ` (+${col.distinctProposed.length - 3} more)` : '');

          return (
            <div
              key={col.columnName}
              className="flex flex-col justify-between rounded-2xl border border-sky-100 bg-[#F9FCFF] p-4 transition-shadow hover:shadow-sm"
            >
              <div>
                {/* Header: Column name, Semantic Type badge, Missing count */}
                <div className="flex flex-wrap items-start justify-between gap-2">
                  <div>
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono text-sm font-bold text-[#101828]">
                        {col.columnName}
                      </span>
                      <span
                        className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${badgeClass}`}
                      >
                        {col.semanticType}
                      </span>
                    </div>
                    <p className="mt-1 text-xs text-ink-muted">
                      <span className="font-semibold text-[#101828]">
                        {col.missingCount} missing value{col.missingCount === 1 ? '' : 's'}
                      </span>
                      {col.missingPct !== null && ` (${col.missingPct}%)`} &bull;{' '}
                      {col.items.length} suggested row{col.items.length === 1 ? '' : 's'}
                    </p>
                  </div>

                  {col.confidence !== null && col.confidence !== undefined && (
                    <span className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 font-mono text-[11px] font-bold text-sky-700">
                      {Math.round(col.confidence * 100)}% conf.
                    </span>
                  )}
                </div>

                {/* Method & Proposed Value */}
                <div className="mt-3 grid grid-cols-1 gap-2.5 rounded-xl border border-sky-100 bg-white p-3 sm:grid-cols-2">
                  <div>
                    <span className="block text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                      Recommended Method
                    </span>
                    <span className="mt-0.5 block text-xs font-bold text-[#101828]">
                      {col.strategy}
                    </span>
                  </div>
                  <div>
                    <span className="block text-[10px] font-semibold uppercase tracking-wider text-ink-subtle">
                      Proposed Value
                    </span>
                    {col.actionType === 'preserve_missing' ? (
                      <span className="mt-0.5 inline-flex items-center gap-1 rounded-md bg-amber-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-amber-800 ring-1 ring-amber-200">
                        <ShieldAlert className="h-3 w-3" />
                        Preserve Missing
                      </span>
                    ) : (
                      <span
                        className="mt-0.5 block truncate font-mono text-xs font-semibold text-emerald-700"
                        title={proposedSummary}
                      >
                        {proposedSummary}
                      </span>
                    )}
                  </div>
                </div>

                {/* Reasoning */}
                <p className="mt-3 text-xs leading-relaxed text-ink-muted">{col.explanation}</p>
                {col.calculation && (
                  <p className="mt-1.5 rounded-lg bg-[#EAF6FF]/60 px-2.5 py-1.5 font-mono text-[11px] text-[#101828]">
                    {col.calculation}
                  </p>
                )}

                {col.items.length > 1 && (
                  <button
                    type="button"
                    onClick={() => toggleExpand(col.columnName)}
                    className="mt-2 inline-flex items-center gap-1 text-[11px] font-semibold text-sky-700 hover:text-sky-900"
                  >
                    {isExpanded ? (
                      <>
                        Hide row proposals <ChevronUp className="h-3 w-3" />
                      </>
                    ) : (
                      <>
                        Show {col.items.length} row proposals <ChevronDown className="h-3 w-3" />
                      </>
                    )}
                  </button>
                )}

                {isExpanded && (
                  <div className="mt-2 max-h-36 space-y-1 overflow-y-auto rounded-xl border border-sky-100 bg-white p-2.5 text-[11px]">
                    {col.items.map((item) => (
                      <div
                        key={item.id}
                        className="flex items-center justify-between gap-2 border-b border-sky-50 py-1 last:border-b-0"
                      >
                        <span className="font-mono text-ink-muted">Row {item.row_number}</span>
                        <span className="font-mono font-semibold text-[#101828]">
                          {item.proposed_value}
                        </span>
                        <span className="capitalize text-ink-subtle">{item.status}</span>
                      </div>
                    ))}
                  </div>
                )}
              </div>

              {/* Footer: Change Method + Approve / Reject Column */}
              <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-sky-100 pt-3">
                {col.availableMethods.length > 1 && !isAllApplied ? (
                  <label className="flex items-center gap-1.5 text-xs">
                    <SlidersHorizontal className="h-3.5 w-3.5 text-sky-600" />
                    <span className="font-semibold text-ink-muted">Method:</span>
                    <select
                      aria-label={`Change missing-value method for ${col.columnName}`}
                      value={col.methodKey}
                      disabled={isChanging}
                      onChange={(e) => handleMethodSelect(col.columnName, e.target.value)}
                      className="rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-xs font-semibold text-[#101828] focus:border-sky-400 focus:outline-none disabled:opacity-60"
                    >
                      {col.availableMethods.map((m) => (
                        <option key={m.key} value={m.key}>
                          {m.label}
                        </option>
                      ))}
                    </select>
                  </label>
                ) : (
                  <span className="text-[11px] font-medium text-ink-subtle">
                    {isAllApplied ? 'Applied to cleaned export' : 'Fixed policy for this column'}
                  </span>
                )}

                {!isAllApplied && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={isBusy || isChanging || isAllApproved}
                      onClick={() => handleColumnBulk(col.columnName, col.modifiableIds, 'approved')}
                      className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-xs font-semibold transition-colors ${
                        isAllApproved
                          ? 'bg-emerald-600 text-white'
                          : 'border border-emerald-200 bg-white text-emerald-700 hover:bg-emerald-50'
                      } disabled:opacity-60`}
                    >
                      <CheckCheck className="h-3.5 w-3.5" />
                      Approve{col.approvedCount > 0 && !isAllApproved ? ` (${col.pendingCount + col.rejectedCount})` : ''}
                    </button>
                    <button
                      type="button"
                      disabled={isBusy || isChanging || col.rejectedCount === col.items.length}
                      onClick={() => handleColumnBulk(col.columnName, col.modifiableIds, 'rejected')}
                      className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 text-xs font-semibold text-rose-600 transition-colors hover:bg-rose-50 disabled:opacity-60"
                    >
                      <X className="h-3.5 w-3.5" />
                      Reject
                    </button>
                  </div>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
