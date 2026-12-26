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
    fallbackDesc: 'Expected records with valid, readable audio files or fetched URLs and required metadata.',
  },
  {
    key: 'uniqueness',
    field: 'uniqueness_score',
    label: 'Uniqueness',
    weight: '25%',
    fallbackDesc: 'Non-duplicate recordings accounting for SHA-256 exact copies and DSP fingerprint near-duplicates.',
  },
  {
    key: 'validity',
    field: 'validity_score',
    label: 'Validity',
    weight: '25%',
    fallbackDesc: 'Recordings meeting container signature, silence, clipping, volume, noise, and duration rules.',
  },
  {
    key: 'consistency',
    field: 'consistency_score',
    label: 'Consistency',
    weight: '20%',
    fallbackDesc: 'Recordings and metadata conforming to sample rate, channels, format, and label standards.',
  },
];

function scoreToneClass(score) {
  if (score === null || score === undefined) return 'text-ink-subtle';
  if (score >= 90) return 'text-emerald-700';
  if (score >= 75) return 'text-sky-700';
  if (score >= 55) return 'text-amber-700';
  return 'text-rose-700';
}

function fmtScore(val, suffix = '') {
  if (val === null || val === undefined) return 'N/A';
  return `${Number(val).toFixed(1)}${suffix}`;
}

export default function AudioQualityEvaluationSection({ qualityEvaluation }) {
  const [showMethodology, setShowMethodology] = useState(false);

  if (!qualityEvaluation || !qualityEvaluation.before) return null;

  const before = qualityEvaluation.before;
  const after = qualityEvaluation.after || null;
  const comparison = qualityEvaluation.comparison || null;
  const defs = before.metric_definitions || {};

  const beforeOverall = before.overall_score ?? null;
  const afterOverall = after ? after.overall_score ?? null : null;
  const overallDelta =
    comparison && comparison.overall_delta !== undefined
      ? comparison.overall_delta
      : beforeOverall !== null && afterOverall !== null
      ? Number((afterOverall - beforeOverall).toFixed(1))
      : null;

  const chartData = [
    {
      name: 'Overall DQS',
      Before: beforeOverall ?? 0,
      ...(after ? { After: afterOverall ?? 0 } : {}),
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
          <TrendingUp className="h-3 w-3" />+{Number(delta).toFixed(1)}
        </span>
      );
    }
    if (delta < 0) {
      return (
        <span className="inline-flex items-center gap-1 rounded-full border border-rose-200 bg-rose-50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700">
          <TrendingDown className="h-3 w-3" />
          {Number(delta).toFixed(1)}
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
      aria-label="Before and After Audio Data Quality Evaluation"
      data-testid="audio-quality-evaluation-section"
      className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5"
    >
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3 border-b border-sky-100 pb-4">
        <div className="flex items-start gap-3">
          <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-700">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <h2 className="text-base font-bold text-[#101828]">
              Audio Data Quality Evaluation (Before &amp; After Correction)
            </h2>
            <p className="text-xs text-ink-muted mt-0.5">
              DQS = 0.30 &times; Completeness + 0.25 &times; Uniqueness + 0.25 &times; Validity +
              0.20 &times; Consistency &bull; WER/CER tracked separately
            </p>
          </div>
        </div>

        <button
          type="button"
          onClick={() => setShowMethodology((v) => !v)}
          className="inline-flex items-center gap-1.5 self-start rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 py-1.5 text-xs font-semibold text-sky-800 hover:bg-[#EAF6FF]"
        >
          <Info className="h-3.5 w-3.5" />
          {showMethodology ? 'Hide Metric Definitions' : 'Metric Definitions & Policy'}
        </button>
      </div>

      {showMethodology && (
        <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-2 text-xs text-ink-muted">
          <p className="font-semibold text-[#101828]">{before.formula_notes}</p>
          {before.na_reason && (
            <p className="text-amber-800 font-medium">Policy Note: {before.na_reason}</p>
          )}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-2 pt-1">
            {DIMENSION_META.map((dim) => (
              <div key={dim.key} className="rounded-lg border border-sky-100 bg-white px-3 py-2">
                <span className="font-semibold text-[#101828]">
                  {dim.label} ({dim.weight}, n={before.denominators?.[dim.key] ?? 0}):{' '}
                </span>
                <span>{defs[dim.key]?.definition || dim.fallbackDesc}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Summary Cards: Original | Cleaned | Score Improvement */}
      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-sky-700">
            Original Audio DQS
          </p>
          <div className="flex items-baseline gap-2">
            <span
              data-testid="audio-before-dqs-score"
              className={`text-3xl font-bold ${scoreToneClass(beforeOverall)}`}
            >
              {fmtScore(beforeOverall)}
            </span>
            {beforeOverall !== null && <span className="text-xs text-ink-subtle">/ 100</span>}
          </div>
          <p className="text-[11px] text-ink-muted">
            {before.readable_audio_files ?? 0}/{before.total_records ?? 0} readable &bull;{' '}
            {before.total_issues ?? 0} issue(s) detected
          </p>
        </div>

        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-emerald-700">
            Cleaned Audio DQS
          </p>
          {after ? (
            <>
              <div className="flex items-baseline gap-2">
                <span
                  data-testid="audio-after-dqs-score"
                  className={`text-3xl font-bold ${scoreToneClass(afterOverall)}`}
                >
                  {fmtScore(afterOverall)}
                </span>
                {afterOverall !== null && <span className="text-xs text-ink-subtle">/ 100</span>}
              </div>
              <p className="text-[11px] text-ink-muted">
                {after.export_filename || 'Cleaned export'} &bull; {after.total_issues ?? 0} remaining
                &bull; {after.removed_count ?? 0} removed &bull; {after.replaced_count ?? 0} replaced
                {after.transformed_count ? ` • ${after.transformed_count} processed` : ''}
              </p>
            </>
          ) : (
            <>
              <p
                data-testid="audio-after-dqs-not-evaluated"
                className="text-sm font-semibold text-ink-muted pt-1"
              >
                After Correction: Not evaluated yet.
              </p>
              <p className="text-[11px] text-ink-subtle">
                Approve and apply corrections to evaluate the cleaned audio export.
              </p>
            </>
          )}
        </div>

        <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-4 space-y-1.5">
          <p className="text-[11px] font-bold uppercase tracking-wider text-indigo-700">
            Score Improvement &amp; Resolution
          </p>
          {after && overallDelta !== null ? (
            <>
              <div className="flex items-center gap-2.5">
                <span
                  data-testid="audio-dqs-delta"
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
                Resolved {comparison?.issues_resolved ?? 0} of {comparison?.issues_before ?? 0} issue(s)
              </p>
            </>
          ) : (
            <>
              <p className="text-sm font-semibold text-ink-muted pt-1">Awaiting cleaned export</p>
              <p className="text-[11px] text-ink-subtle">
                Before/after deltas appear automatically once corrections are applied.
              </p>
            </>
          )}
        </div>
      </div>

      {/* Dimension Breakdown + Before/After Bar Chart */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-start">
        <div className="lg:col-span-6 grid grid-cols-1 sm:grid-cols-2 gap-3">
          {DIMENSION_META.map((dim) => {
            const bScore = before[dim.field];
            const aScore = after ? after[dim.field] : null;
            const delta =
              bScore !== null && bScore !== undefined && aScore !== null && aScore !== undefined
                ? Number((Number(aScore) - Number(bScore)).toFixed(1))
                : null;
            return (
              <div
                key={dim.key}
                className="rounded-xl border border-sky-100 bg-white p-3.5 space-y-2"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-[#101828]">
                    {dim.label} <span className="font-normal text-ink-subtle">({dim.weight})</span>
                  </span>
                  {renderDeltaBadge(delta)}
                </div>
                <div className="flex items-center gap-2 text-sm font-bold">
                  <span className={scoreToneClass(bScore)}>{fmtScore(bScore, '%')}</span>
                  {after && (
                    <>
                      <ArrowRight className="h-3.5 w-3.5 text-ink-subtle" />
                      <span className={scoreToneClass(aScore)}>{fmtScore(aScore, '%')}</span>
                    </>
                  )}
                </div>
              </div>
            );
          })}
        </div>

        <div className="lg:col-span-6 rounded-xl border border-sky-100 bg-[#F9FCFF] p-4">
          <div className="flex items-center justify-between mb-2">
            <h3 className="text-xs font-bold text-[#101828] flex items-center gap-1.5">
              <BarChart3 className="h-4 w-4 text-sky-600" />
              Before vs After Audio DQS Dimensions
            </h3>
          </div>
          <div className="h-52 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chartData} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#475467' }} />
                <Tooltip />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="Before" fill="#0284C7" radius={[4, 4, 0, 0]} />
                {after && <Bar dataKey="After" fill="#10B981" radius={[4, 4, 0, 0]} />}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>
    </section>
  );
}
