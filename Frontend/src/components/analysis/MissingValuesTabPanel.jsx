import React, { useMemo } from 'react';
import { CheckCircle2 } from 'lucide-react';
import MissingValueColumnGroupPanel from './MissingValueColumnGroupPanel';
import { computeCategoryCounts } from '../../utils/suggestionStatus';

export default function MissingValuesTabPanel({
  suggestions = [],
  missingOverview = {},
  onBulkDecide,
  onChangeMissingMethod,
}) {
  const missingSuggs = useMemo(
    () => suggestions.filter((s) => s.issue_category === 'missing_value'),
    [suggestions]
  );

  const stats = useMemo(() => {
    const cols = new Set(missingSuggs.map((s) => s.target_column).filter(Boolean));
    const statusCounts = computeCategoryCounts(missingSuggs);
    const preserved = missingSuggs.filter((s) => s.action_type === 'preserve_missing').length;
    return {
      columnsCount: missingOverview?.columns_with_missing ?? cols.size,
      totalCells: missingOverview?.total_missing_cells ?? missingSuggs.length,
      actionableCount: statusCounts.actionable,
      pendingCount: statusCounts.pending,
      approvedCount: statusCounts.approved,
      appliedCount: statusCounts.applied,
      preservedCount: preserved,
    };
  }, [missingSuggs, missingOverview]);

  if (missingSuggs.length === 0) {
    return (
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 text-center shadow-card">
        <CheckCircle2 className="mx-auto h-9 w-9 text-emerald-600" />
        <h3 className="mt-3 text-base font-bold text-[#101828]">No Missing Values Detected</h3>
        <p className="mt-1 text-xs text-ink-muted">
          Every column in this dataset version has complete, non-empty records.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          {
            label: 'Columns with Missing',
            value: stats.columnsCount,
            subtitle: `${stats.totalCells} total cells detected`,
            accent: 'text-[#101828]',
          },
          {
            label: 'Unresolved Missing Cells',
            value: stats.actionableCount,
            subtitle: `${stats.pendingCount} pending, ${stats.approvedCount} approved`,
            accent: 'text-sky-700',
          },
          {
            label: 'Applied to Export',
            value: stats.appliedCount,
            subtitle: `${stats.approvedCount} ready to apply`,
            accent: 'text-emerald-700',
          },
          {
            label: 'Protected (Preserve)',
            value: stats.preservedCount,
            subtitle: 'Requires explicit approval',
            accent: 'text-amber-700',
          },
        ].map((card) => (
          <div
            key={card.label}
            className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
          >
            <p className="text-[11px] font-semibold text-ink-subtle">{card.label}</p>
            <p className={`mt-1 font-mono text-2xl font-bold ${card.accent}`}>{card.value}</p>
            <p className="mt-1 text-[11px] text-ink-muted">{card.subtitle}</p>
          </div>
        ))}
      </div>

      <MissingValueColumnGroupPanel
        suggestions={missingSuggs}
        onBulkDecide={onBulkDecide}
        onChangeMissingMethod={onChangeMissingMethod}
      />
    </div>
  );
}
