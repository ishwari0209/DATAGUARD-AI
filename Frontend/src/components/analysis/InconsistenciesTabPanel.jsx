import React, { useMemo, useState } from 'react';
import {
  AlertCircle,
  ArrowRight,
  CalendarClock,
  Check,
  CheckCheck,
  CheckCircle2,
  Type,
  X,
} from 'lucide-react';
import { computeCategoryCounts, isActionableSuggestion } from '../../utils/suggestionStatus';

const STATUS_BADGE = {
  pending: 'bg-amber-50 text-amber-700 ring-amber-200',
  approved: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  rejected: 'bg-rose-50 text-rose-700 ring-rose-200',
  applied: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
};

export default function InconsistenciesTabPanel({
  suggestions = [],
  findings = [],
  onDecide,
  onBulkDecide,
}) {
  const [kindFilter, setKindFilter] = useState('all');
  const [statusFilter, setStatusFilter] = useState('all');
  const [busyId, setBusyId] = useState(null);

  const fmtSuggs = useMemo(
    () => suggestions.filter((s) => s.issue_category === 'formatting_inconsistency'),
    [suggestions]
  );

  const ambiguousDateFindings = useMemo(
    () => findings.filter((f) => f.issue_type === 'ambiguous_date'),
    [findings]
  );

  const counts = useMemo(() => {
    const textItems = fmtSuggs.filter((s) => s.action_type === 'standardize_text');
    const dateItems = fmtSuggs.filter((s) => s.action_type === 'normalize_date');
    const allCounts = computeCategoryCounts(fmtSuggs);
    const textCounts = computeCategoryCounts(textItems);
    const dateCounts = computeCategoryCounts(dateItems);
    const pendingIds = fmtSuggs.filter((s) => s.status === 'pending').map((s) => s.id);
    return {
      all: allCounts,
      text: textCounts,
      dates: dateCounts,
      ambiguous: ambiguousDateFindings.length,
      pendingIds,
    };
  }, [fmtSuggs, ambiguousDateFindings]);

  const filtered = useMemo(() => {
    return fmtSuggs.filter((s) => {
      if (kindFilter === 'text' && s.action_type !== 'standardize_text') return false;
      if (kindFilter === 'date' && s.action_type !== 'normalize_date') return false;
      if (statusFilter === 'actionable' && !isActionableSuggestion(s)) return false;
      if (
        statusFilter !== 'all' &&
        statusFilter !== 'actionable' &&
        s.status !== statusFilter
      ) {
        return false;
      }
      return true;
    });
  }, [fmtSuggs, kindFilter, statusFilter]);

  const handleAction = async (id, decision) => {
    if (!onDecide) return;
    setBusyId(id);
    try {
      await onDecide(id, decision);
    } finally {
      setBusyId(null);
    }
  };

  if (fmtSuggs.length === 0 && ambiguousDateFindings.length === 0) {
    return (
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-12 text-center shadow-card">
        <CheckCircle2 className="mx-auto h-9 w-9 text-emerald-600" />
        <h3 className="mt-3 text-base font-bold text-[#101828]">No Formatting Inconsistencies</h3>
        <p className="mt-1 text-xs text-ink-muted">
          Text capitalization, whitespace, category labels, and date formats are consistent across
          this dataset version.
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        {[
          {
            label: 'Unresolved Formatting Fixes',
            value: counts.all.actionable,
            subtitle: `${counts.all.total} total detected, ${counts.all.applied} applied, ${counts.all.pending} pending${counts.all.approved > 0 ? `, ${counts.all.approved} approved` : ''}`,
            accent: 'text-[#101828]',
          },
          {
            label: 'Case & Whitespace',
            value: counts.text.total,
            subtitle: `${counts.text.total} total detected, ${counts.text.applied} applied, ${counts.text.pending} pending${counts.text.approved > 0 ? `, ${counts.text.approved} approved` : ''}`,
            accent: 'text-sky-700',
          },
          {
            label: 'Date Standardization',
            value: counts.dates.total,
            subtitle: `${counts.dates.total} total detected, ${counts.dates.applied} applied, ${counts.dates.pending} pending${counts.dates.approved > 0 ? `, ${counts.dates.approved} approved` : ''}`,
            accent: 'text-violet-700',
          },
          {
            label: 'Ambiguous Dates Protected',
            value: counts.ambiguous,
            subtitle: 'Safely preserved without silent edits',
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

      {ambiguousDateFindings.length > 0 && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 shadow-card">
          <div className="flex items-start gap-2.5">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
                Ambiguous Dates Left Unmodified ({ambiguousDateFindings.length})
              </p>
              <p className="mt-0.5 text-xs text-amber-800">
                Dates with both month &amp; day &le; 12 where DD/MM vs MM/DD could not be verified
                were safely preserved without silent reformatting:
              </p>
              <div className="mt-2 flex flex-wrap gap-2">
                {ambiguousDateFindings.map((f) => (
                  <span
                    key={f.id}
                    className="rounded-lg border border-amber-200 bg-white px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-900"
                  >
                    {f.column_name} (Row {f.row_number}): &ldquo;{f.observed_value}&rdquo;
                  </span>
                ))}
              </div>
            </div>
          </div>
        </div>
      )}

      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
        <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
          <div className="flex flex-wrap items-center gap-2 text-xs">
            {[
              { key: 'all', label: `All Inconsistencies (${counts.all.total})` },
              { key: 'text', label: `Text & Labels (${counts.text.total})` },
              { key: 'date', label: `Date Formats (${counts.dates.total})` },
            ].map((tab) => (
              <button
                key={tab.key}
                type="button"
                onClick={() => setKindFilter(tab.key)}
                className={`rounded-xl px-3 py-1.5 font-semibold transition-colors ${
                  kindFilter === tab.key
                    ? 'bg-[#101828] text-white'
                    : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {counts.pendingIds.length > 0 && onBulkDecide && (
            <button
              type="button"
              onClick={() => onBulkDecide(counts.pendingIds, 'approved')}
              className="inline-flex items-center gap-1.5 self-start rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700"
            >
              <CheckCheck className="h-3.5 w-3.5" />
              Approve All Formatting ({counts.pendingIds.length})
            </button>
          )}
        </div>

        <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-sky-100 pt-3 text-[11px]">
          {[
            { key: 'all', label: `All (${counts.all.total})` },
            { key: 'actionable', label: `Unresolved (${counts.all.actionable})` },
            { key: 'pending', label: `Pending (${counts.all.pending})` },
            { key: 'approved', label: `Approved (${counts.all.approved})` },
            { key: 'applied', label: `Applied (${counts.all.applied})` },
            { key: 'rejected', label: `Rejected (${counts.all.rejected})` },
          ].map((stTab) => (
            <button
              key={stTab.key}
              type="button"
              onClick={() => setStatusFilter(stTab.key)}
              className={`rounded-lg px-2.5 py-1 font-semibold transition-colors ${
                statusFilter === stTab.key
                  ? 'bg-sky-700 text-white'
                  : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
              }`}
            >
              {stTab.label}
            </button>
          ))}
        </div>

        <div className="custom-scrollbar mt-4 overflow-x-auto rounded-xl border border-sky-100">
          <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
            <thead className="bg-[#F5FAFF] text-ink-subtle">
              <tr>
                <th className="px-4 py-3 font-semibold">Column &amp; Row</th>
                <th className="px-4 py-3 font-semibold">Original &rarr; Standardized</th>
                <th className="px-4 py-3 font-semibold">Normalization Rule</th>
                <th className="px-4 py-3 font-semibold">Status</th>
                <th className="px-4 py-3 text-right font-semibold">Actions</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-sky-50 bg-white">
              {filtered.map((item) => {
                const ev = item.evidence || {};
                const isDate = item.action_type === 'normalize_date';
                const isApplied = item.status === 'applied';
                const isBusy = busyId === item.id;

                return (
                  <tr key={item.id} className="hover:bg-[#F8FBFF]">
                    <td className="whitespace-nowrap px-4 py-3.5">
                      <div className="flex items-center gap-1.5">
                        {isDate ? (
                          <CalendarClock className="h-3.5 w-3.5 text-violet-600" />
                        ) : (
                          <Type className="h-3.5 w-3.5 text-sky-600" />
                        )}
                        <span className="font-mono font-bold text-[#101828]">
                          {item.target_column}
                        </span>
                      </div>
                      <p className="mt-0.5 text-[11px] text-ink-subtle">Row {item.row_number}</p>
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="flex flex-wrap items-center gap-2">
                        <span className="rounded-lg bg-amber-50 px-2.5 py-1 font-mono text-[11px] text-amber-800 ring-1 ring-amber-200">
                          &ldquo;{item.original_value}&rdquo;
                        </span>
                        <ArrowRight className="h-3.5 w-3.5 text-sky-500" />
                        <span className="rounded-lg bg-emerald-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
                          &ldquo;{item.proposed_value}&rdquo;
                        </span>
                      </div>
                    </td>
                    <td className="max-w-md px-4 py-3.5">
                      <p className="font-semibold text-[#101828]">
                        {ev.rule_applied || item.strategy}
                      </p>
                      <p className="mt-0.5 text-xs text-ink-muted">{item.explanation}</p>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5">
                      <span
                        className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ring-1 ring-inset ${
                          STATUS_BADGE[item.status] || STATUS_BADGE.pending
                        }`}
                      >
                        {item.status}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 text-right">
                      {isApplied ? (
                        <span className="text-[11px] font-semibold text-sky-700">Applied</span>
                      ) : (
                        <div className="inline-flex items-center gap-1.5">
                          <button
                            type="button"
                            disabled={isBusy || item.status === 'approved'}
                            onClick={() => handleAction(item.id, 'approved')}
                            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold ${
                              item.status === 'approved'
                                ? 'bg-emerald-600 text-white'
                                : 'border border-emerald-200 bg-white text-emerald-700 hover:bg-emerald-50'
                            } disabled:opacity-60`}
                          >
                            <Check className="h-3.5 w-3.5" />
                            Approve
                          </button>
                          <button
                            type="button"
                            disabled={isBusy || item.status === 'rejected'}
                            onClick={() => handleAction(item.id, 'rejected')}
                            className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-semibold ${
                              item.status === 'rejected'
                                ? 'bg-rose-600 text-white'
                                : 'border border-rose-200 bg-white text-rose-600 hover:bg-rose-50'
                            } disabled:opacity-60`}
                          >
                            <X className="h-3.5 w-3.5" />
                            Reject
                          </button>
                        </div>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
