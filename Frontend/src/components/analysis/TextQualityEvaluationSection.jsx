import { useState } from 'react';
import {
  ArrowRight,
  BarChart3,
  Info,
  Minus,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const DIMENSION_META = [
  {
    key: 'completeness',
    field: 'completeness_score',
    label: 'Completeness',
    weight: '30%',
    fallbackDesc: 'Percentage of records with meaningful, non-empty text.',
  },
  {
    key: 'uniqueness',
    field: 'uniqueness_score',
    label: 'Uniqueness',
    weight: '25%',
    fallbackDesc: 'Percentage of unique records accounting for duplicate policy.',
  },
  {
    key: 'validity',
    field: 'validity_score',
    label: 'Validity',
    weight: '25%',
    fallbackDesc: 'Percentage of records satisfying text validation & noise rules.',
  },
  {
    key: 'consistency',
    field: 'consistency_score',
    label: 'Consistency',
    weight: '20%',
    fallbackDesc: 'Percentage of records following formatting and structural rules.',
  },
];

function scoreToneClass(score) {
  if (score === null || score === undefined) return 'text-ink-subtle';
  if (score >= 90) return 'text-emerald-700';
  if (score >= 75) return 'text-sky-700';
  if (score >= 55) return 'text-amber-700';
  return 'text-rose-700';
}

export default function TextQualityEvaluationSection({ qualityEvaluation }) {
  const [showMethodology, setShowMethodology] = useState(false);

  if (!qualityEvaluation || !qualityEvaluation.before) return null;

  const before = qualityEvaluation.before;
  const after = qualityEvaluation.after || null;
  const comparison = qualityEvaluation.comparison || null;
  const defs = before.metric_definitions || {};

  const beforeOverall = Number(before.overall_score ?? 0);
  const afterOverall = after ? Number(after.overall_score ?? 0) : null;
  const overallDelta =
    comparison && comparison.overall_delta !== undefined && comparison.overall_delta !== null
      ? Number(comparison.overall_delta)
      : afterOverall !== null
      ? Number((afterOverall - beforeOverall).toFixed(1))
      : null;

  const chartData = [
    {
      name: 'Overall DQS',
      Before: beforeOverall,
      ...(after ? { After: afterOverall } : {}),
    },
    ...DIMENSION_META.map((dim) => ({
      name: dim.label,
      Before: Number(before[dim.field] ?? 0),
      ...(after ? { After: Number(after[dim.field] ?? 0) } : {}),
    })),
  ];

  const renderDeltaBadge = (delta) => {
    if (delta === null || delta === undefined) return null;
    if (delta > 0) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
          <TrendingUp className="h-3 w-3" />+{delta.toFixed(1)}
        </span>
      );
    }
    if (delta < 0) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700">
          <TrendingDown className="h-3 w-3" />
          {delta.toFixed(1)}
        </span>
      );
    }
    return (
      <span className="inline-flex items-center gap-1 rounded-full border border-slate-200 bg-slate-50 px-2.5 py-0.5 text-[11px] font-semibold text-slate-600">
        <Minus className="h-3 w-3" />
        0.0
      </span>
    );
  };

  return (
    <section
      aria-label="Before and After Data Quality Evaluation"
      data-testid="text-quality-evaluation-section"
      className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5"
    >
      {/* Header Row */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-sky-100 pb-4">
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-700">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-[#101828]">
              Data Quality Evaluation (Before &amp; After Correction)
            </h2>
            <p className="text-xs text-ink-muted mt-0.5">
              DQS = 0.30 &times; Completeness + 0.25 &times; Uniqueness + 0.25 &times; Validity +
              0.20 &times; Consistency
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setShowMethodology((v) => !v)}
          className="inline-flex items-center gap-1.5 self-start rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 text-xs font-semibold text-sky-800 hover:bg-[#EAF6FF]"
        >
          <Info className="h-3.5 w-3.5" />
          {showMethodology ? 'Hide Metric Definitions' : 'Metric Definitions & Formula'}
        </button>
      </div>

      {showMethodology && (
        <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-2 text-xs text-ink-muted">
          <p className="font-semibold text-[#101828]">{before.formula_notes}</p>
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1">
            {DIMENSION_META.map((dim) => (
              <div key={dim.key} className="rounded-lg border border-sky-100 bg-white px-3 py-2">
                <span className="font-semibold text-[#101828]">
                  {dim.label} ({dim.weight}):{' '}
                </span>
                <span>{defs[dim.key]?.definition || dim.fallbackDesc}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Summary Cards: Before | After | Quality Improvement */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-sky-700">
            Before Correction Score
          </p>
          <div className="flex items-baseline gap-2">
            <span
              data-testid="before-dqs-score"
              className={`text-3xl font-bold ${scoreToneClass(beforeOverall)}`}
            >
              {beforeOverall.toFixed(1)}
            </span>
            <span className="text-xs text-ink-subtle">/ 100</span>
          </div>
          <p className="text-[11px] text-ink-muted">
            Original dataset &bull; {before.total_records} record(s) &bull; {before.total_issues}{' '}
            issue(s)
          </p>
        </div>

        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-emerald-700">
            After Correction Score
          </p>
          {after ? (
            <>
              <div className="flex items-baseline gap-2">
                <span
                  data-testid="after-dqs-score"
                  className={`text-3xl font-bold ${scoreToneClass(afterOverall)}`}
                >
                  {afterOverall.toFixed(1)}
                </span>
                <span className="text-xs text-ink-subtle">/ 100</span>
              </div>
              <p className="text-[11px] text-ink-muted">
                {after.export_filename || 'Cleaned output'} &bull; {after.total_records} record(s){' '}
                &bull; {after.total_issues} issue(s)
              </p>
            </>
          ) : (
            <>
              <p
                data-testid="after-dqs-not-evaluated"
                className="text-sm font-semibold text-ink-muted pt-1"
              >
                After Correction: Not evaluated yet.
              </p>
              <p className="text-[11px] text-ink-subtle">
                Approve and apply corrections to evaluate the actual cleaned dataset.
              </p>
            </>
          )}
        </div>

        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-indigo-700">
            Quality Improvement
          </p>
          {overallDelta !== null ? (
            <>
              <div className="flex items-center gap-2.5">
                <span
                  data-testid="dqs-delta"
                  className={`text-3xl font-bold ${
                    overallDelta > 0
                      ? 'text-emerald-700'
                      : overallDelta < 0
                      ? 'text-rose-700'
                      : 'text-slate-700'
                  }`}
                >
                  {overallDelta > 0 ? `+${overallDelta.toFixed(1)}` : overallDelta.toFixed(1)}
                </span>
                <span className="text-xs text-ink-subtle">pts</span>
                {renderDeltaBadge(overallDelta)}
              </div>
              <p className="text-[11px] text-ink-muted">
                {comparison?.issues_resolved !== undefined
                  ? `${comparison.issues_resolved >= 0 ? comparison.issues_resolved : 0} issue(s) resolved`
                  : 'Re-evaluated on cleaned output'}
              </p>
            </>
          ) : (
            <>
              <p className="text-2xl font-bold text-ink-subtle">—</p>
              <p className="text-[11px] text-ink-subtle">
                Comparison appears once corrections are applied.
              </p>
            </>
          )}
        </div>
      </div>

      {/* Main Content: Dimension Cards + Before vs After Bar Chart */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-5 items-stretch">
        {/* 4 Individual Dimension Comparisons */}
        <div className="xl:col-span-6 grid grid-cols-1 sm:grid-cols-2 gap-3.5">
          {DIMENSION_META.map((dim) => {
            const bScore = Number(before[dim.field] ?? 0);
            const aScore = after ? Number(after[dim.field] ?? 0) : null;
            const delta = aScore !== null ? Number((aScore - bScore).toFixed(1)) : null;
            return (
              <div
                key={dim.key}
                data-testid={`dim-card-${dim.key}`}
                className="rounded-xl border border-sky-100 bg-[#F9FCFF] p-4 space-y-2.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-[#101828]">{dim.label}</span>
                  <div className="flex items-center gap-1.5">
                    <span className="rounded bg-[#EAF6FF] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-700">
                      {dim.weight}
                    </span>
                    {renderDeltaBadge(delta)}
                  </div>
                </div>

                <div className="flex items-baseline gap-2 text-xs">
                  <span className="font-mono text-base font-bold text-[#101828]">
                    {bScore.toFixed(1)}%
                  </span>
                  <ArrowRight className="h-3.5 w-3.5 text-ink-subtle" />
                  <span
                    className={`font-mono text-base font-bold ${
                      aScore !== null ? 'text-emerald-700' : 'text-ink-subtle'
                    }`}
                  >
                    {aScore !== null ? `${aScore.toFixed(1)}%` : 'Not evaluated yet'}
                  </span>
                </div>

                <div className="space-y-1">
                  <div className="h-1.5 w-full overflow-hidden rounded-full bg-sky-100">
                    <div
                      className="h-full rounded-full bg-sky-500 transition-all"
                      style={{ width: `${Math.min(100, Math.max(0, bScore))}%` }}
                    />
                  </div>
                  {aScore !== null && (
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-emerald-100">
                      <div
                        className="h-full rounded-full bg-emerald-500 transition-all"
                        style={{ width: `${Math.min(100, Math.max(0, aScore))}%` }}
                      />
                    </div>
                  )}
                </div>

                <p className="text-[11px] leading-snug text-ink-subtle">
                  {defs[dim.key]?.definition || dim.fallbackDesc}
                </p>
              </div>
            );
          })}
        </div>

        {/* Before vs After Recharts Comparison Chart */}
        <div className="xl:col-span-6 rounded-xl border border-sky-100 bg-[#F9FCFF] p-4 flex flex-col justify-between">
          <div className="flex items-center justify-between gap-2 mb-2">
            <div>
              <h3 className="text-xs font-bold text-[#101828]">
                Before vs After Quality Comparison
              </h3>
              <p className="text-[11px] text-ink-subtle">
                {after
                  ? 'Comparing original uploaded records against cleaned output'
                  : 'Showing original baseline — After bars populate upon Apply'}
              </p>
            </div>
            <BarChart3 className="h-4 w-4 text-sky-600 shrink-0" />
          </div>

          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 11, fill: '#475467' }}
                  axisLine={false}
                  tickLine={false}
                />
                <YAxis
                  domain={[0, 100]}
                  tick={{ fontSize: 11, fill: '#667085' }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  formatter={(value, name) => [`${Number(value).toFixed(1)}`, name]}
                  contentStyle={{ borderRadius: 12, borderColor: '#BAE6FD', fontSize: 12 }}
                />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Before" fill="#0EA5E9" radius={[6, 6, 0, 0]} maxBarSize={36} />
                {after && (
                  <Bar dataKey="After" fill="#10B981" radius={[6, 6, 0, 0]} maxBarSize={36} />
                )}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
}
