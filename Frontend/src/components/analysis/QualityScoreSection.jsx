import React, { useState } from 'react';
import { motion } from 'framer-motion';
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  Layers,
  ShieldCheck,
  Sparkles,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { AnimatedCounter } from '../common/MotionPrimitives';

function scoreTone(score) {
  if (score >= 90) return { ring: '#10B981', badge: 'bg-emerald-50 text-emerald-700', label: 'Strong' };
  if (score >= 75) return { ring: '#0EA5E9', badge: 'bg-[#EAF6FF] text-sky-700', label: 'Good' };
  if (score >= 55) return { ring: '#F59E0B', badge: 'bg-amber-50 text-amber-700', label: 'Moderate' };
  return { ring: '#EF4444', badge: 'bg-rose-50 text-rose-700', label: 'Needs Attention' };
}

export default function QualityScoreSection({
  qualityScore,
  totalIssues = 0,
  affectedRows = 0,
  totalRows = 0,
  columnQuality = [],
}) {
  const [showFormula, setShowFormula] = useState(false);

  if (!qualityScore) return null;

  const overall = Number(qualityScore.overall_score || 0);
  const tone = scoreTone(overall);
  const sev = qualityScore.severity_breakdown || {
    Critical: 0,
    High: 0,
    Medium: 0,
    Low: 0,
  };

  const dimensions = [
    {
      label: 'Completeness',
      score: qualityScore.completeness_score,
      weight: '30%',
      desc: 'Non-missing cells across all rows & columns',
    },
    {
      label: 'Uniqueness',
      score: qualityScore.uniqueness_score,
      weight: '25%',
      desc: 'Absence of exact & key-column duplicate rows',
    },
    {
      label: 'Validity',
      score: qualityScore.validity_score,
      weight: '25%',
      desc: 'Statistical & domain check pass rate',
    },
    {
      label: 'Consistency',
      score: qualityScore.consistency_score,
      weight: '20%',
      desc: 'Uniform text casing, spacing & date formats',
    },
  ];

  const dimensionChartData = dimensions.map((d) => ({
    name: d.label,
    score: Number(d.score || 0),
  }));

  const columnChartData = columnQuality.slice(0, 12).map((c) => ({
    name: c.column.length > 14 ? `${c.column.slice(0, 12)}…` : c.column,
    fullName: c.column,
    score: Number(c.quality_score || 0),
  }));

  const radius = 54;
  const circumference = 2 * Math.PI * radius;
  const strokeOffset = circumference - (Math.min(100, Math.max(0, overall)) / 100) * circumference;

  return (
    <div className="space-y-6">
      {/* Top Row: Overall Score + 4 Dimension Cards */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-12">
        {/* Overall Score Gauge Card */}
        <div className="flex flex-col justify-between rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card xl:col-span-4">
          <div className="flex items-start justify-between gap-2">
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-sky-600">
                Overall Data Quality
              </p>
              <h2 className="mt-1 text-lg font-bold text-[#101828]">
                Quality Score
              </h2>
            </div>
            <span className={`rounded-full px-3 py-1 text-xs font-semibold ${tone.badge}`}>
              {tone.label}
            </span>
          </div>

          <div className="my-5 flex items-center gap-6">
            <div className="relative flex h-32 w-32 shrink-0 items-center justify-center">
              <svg className="h-32 w-32 -rotate-90" viewBox="0 0 128 128">
                <circle
                  cx="64"
                  cy="64"
                  r={radius}
                  stroke="#EAF6FF"
                  strokeWidth="12"
                  fill="none"
                />
                <motion.circle
                  cx="64"
                  cy="64"
                  r={radius}
                  stroke={tone.ring}
                  strokeWidth="12"
                  strokeLinecap="round"
                  fill="none"
                  initial={{ strokeDashoffset: circumference }}
                  animate={{ strokeDashoffset: strokeOffset }}
                  transition={{ duration: 0.9, ease: [0.22, 1, 0.36, 1] }}
                  strokeDasharray={circumference}
                />
              </svg>
              <div className="absolute text-center">
                <span className="text-3xl font-bold tracking-tight text-[#101828]">
                  {overall.toFixed(1)}
                </span>
                <span className="block text-[11px] font-medium text-ink-subtle">
                  / 100
                </span>
              </div>
            </div>

            <div className="space-y-2.5 text-xs">
              <div>
                <p className="text-ink-subtle">Detected Issues</p>
                <p className="text-lg font-bold text-[#101828]">
                  <AnimatedCounter value={totalIssues} />
                </p>
              </div>
              <div>
                <p className="text-ink-subtle">Affected Rows</p>
                <p className="text-lg font-bold text-[#101828]">
                  <AnimatedCounter value={affectedRows} />{' '}
                  <span className="text-xs font-normal text-ink-subtle">
                    / {totalRows}
                  </span>
                </p>
              </div>
            </div>
          </div>

          <div className="border-t border-sky-100 pt-3">
            <button
              type="button"
              onClick={() => setShowFormula((s) => !s)}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
            >
              <Info className="h-3.5 w-3.5" />
              {showFormula ? 'Hide scoring formula' : 'View scoring formula & scope'}
            </button>
            {showFormula && (
              <p className="mt-2 rounded-xl border border-sky-100 bg-[#F5FAFF] p-3 text-[11px] leading-relaxed text-ink-muted">
                {qualityScore.formula_notes}
              </p>
            )}
          </div>
        </div>

        {/* 4 Dimension Cards + Severity Breakdown */}
        <div className="flex flex-col justify-between gap-4 xl:col-span-8">
          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {dimensions.map((dim) => {
              const val = Number(dim.score || 0);
              return (
                <div
                  key={dim.label}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card transition-all hover:-translate-y-0.5 hover:border-sky-300"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-ink-muted">
                      {dim.label}
                    </span>
                    <span className="rounded bg-[#EAF6FF] px-1.5 py-0.5 font-mono text-[10px] font-semibold text-sky-700">
                      {dim.weight}
                    </span>
                  </div>
                  <p className="mt-2.5 text-2xl font-bold text-[#101828]">
                    {val.toFixed(1)}
                    <span className="text-xs font-normal text-ink-subtle">%</span>
                  </p>
                  <div className="mt-3 h-2 w-full overflow-hidden rounded-full bg-[#EAF6FF]">
                    <motion.div
                      initial={{ width: 0 }}
                      animate={{ width: `${Math.min(100, val)}%` }}
                      transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
                      className="h-full rounded-full bg-gradient-to-r from-[#0EA5E9] to-[#38BDF8]"
                    />
                  </div>
                  <p className="mt-2.5 text-[11px] leading-snug text-ink-subtle">
                    {dim.desc}
                  </p>
                </div>
              );
            })}
          </div>

          {/* Severity Breakdown Bar */}
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="flex items-center gap-2">
                <AlertTriangle className="h-4 w-4 text-sky-600" />
                <h3 className="text-sm font-semibold text-[#101828]">
                  Issue Severity Breakdown
                </h3>
              </div>
              <div className="flex flex-wrap items-center gap-2.5 text-xs">
                <span className="inline-flex items-center gap-1.5 rounded-full bg-rose-50 px-3 py-1 font-semibold text-rose-700 ring-1 ring-rose-200">
                  Critical: {sev.Critical || 0}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-orange-50 px-3 py-1 font-semibold text-orange-700 ring-1 ring-orange-200">
                  High: {sev.High || 0}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-amber-50 px-3 py-1 font-semibold text-amber-700 ring-1 ring-amber-200">
                  Medium: {sev.Medium || 0}
                </span>
                <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 font-semibold text-sky-700 ring-1 ring-sky-200">
                  Low: {sev.Low || 0}
                </span>
              </div>
            </div>
          </div>
        </div>
      </div>

      {/* Interactive Recharts Row */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-5">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-[#101828]">
                Quality Dimensions Breakdown
              </h3>
              <p className="text-xs text-ink-subtle">
                Scores across Completeness, Uniqueness, Validity &amp; Consistency
              </p>
            </div>
            <ShieldCheck className="h-4 w-4 text-sky-600" />
          </div>
          <div className="mt-4 h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={dimensionChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} axisLine={false} tickLine={false} />
                <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#667085' }} axisLine={false} tickLine={false} />
                <Tooltip
                  formatter={(value) => [`${value}%`, 'Score']}
                  contentStyle={{ borderRadius: 12, borderColor: '#BAE6FD', fontSize: 12 }}
                />
                <Bar dataKey="score" radius={[8, 8, 0, 0]} maxBarSize={48}>
                  {dimensionChartData.map((entry, idx) => (
                    <Cell key={entry.name} fill={idx % 2 === 0 ? '#0EA5E9' : '#101828'} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-7">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-[#101828]">
                Column-Wise Quality Score
              </h3>
              <p className="text-xs text-ink-subtle">
                Per-column health based on missingness, outliers, and format consistency
              </p>
            </div>
            <Layers className="h-4 w-4 text-sky-600" />
          </div>
          <div className="mt-4 h-60 w-full">
            {columnChartData.length === 0 ? (
              <div className="flex h-full items-center justify-center text-xs text-ink-subtle">
                No column metrics available.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={columnChartData} margin={{ top: 10, right: 10, left: -20, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                  <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} axisLine={false} tickLine={false} />
                  <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#667085' }} axisLine={false} tickLine={false} />
                  <Tooltip
                    formatter={(value) => [`${value}%`, 'Column Score']}
                    labelFormatter={(_, payload) => payload?.[0]?.payload?.fullName || ''}
                    contentStyle={{ borderRadius: 12, borderColor: '#BAE6FD', fontSize: 12 }}
                  />
                  <Bar dataKey="score" fill="#38BDF8" radius={[8, 8, 0, 0]} maxBarSize={42} />
                </BarChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
