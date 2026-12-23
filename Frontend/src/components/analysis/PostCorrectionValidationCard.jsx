import React from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Download,
  RefreshCw,
  ShieldCheck,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import { formatBytes, formatDateTime } from '../../utils/formatters';

export default function PostCorrectionValidationCard({
  cleanedExport,
  onDownloadCleaned,
  onReanalyzeCleaned,
  reanalyzing = false,
}) {
  if (!cleanedExport) return null;

  const report = cleanedExport.validation_report || {};
  const beforeScore = report.before_score;
  const updatedScore = report.updated_score;

  const scoreDelta =
    beforeScore && updatedScore
      ? Number((updatedScore.overall_score - beforeScore.overall_score).toFixed(1))
      : null;

  const resolvedList = report.issues_resolved || [];
  const remainingList = report.issues_remaining || [];
  const newlyDiscoveredList = report.newly_discovered_issues || [];

  return (
    <div className="rounded-2xl border border-emerald-200 bg-white/95 p-6 shadow-card">
      {/* Header Row */}
      <div className="flex flex-col justify-between gap-4 border-b border-emerald-100 pb-5 lg:flex-row lg:items-center">
        <div className="flex items-start gap-3.5">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl bg-emerald-600 text-white shadow-sm">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h4 className="text-base font-bold text-[#101828]">
                Post-Correction Validation Report
              </h4>
              <span className="rounded-full border border-sky-200 bg-[#EAF6FF] px-2.5 py-0.5 font-mono text-[11px] font-semibold text-sky-700">
                {report.dataset_version || cleanedExport.filename}
              </span>
            </div>
            <p className="mt-1 text-xs text-ink-muted">
              {cleanedExport.filename} &bull; {cleanedExport.total_rows} rows &bull;{' '}
              {formatBytes(cleanedExport.file_size)} &bull; Validated{' '}
              {formatDateTime(report.validated_at || cleanedExport.created_at)}
            </p>
            {report.validation_summary && (
              <p className="mt-1.5 text-xs font-medium text-emerald-900">
                {report.validation_summary}
              </p>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => onDownloadCleaned(cleanedExport.filename, cleanedExport.id)}
            className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939]"
          >
            <Download className="h-4 w-4 text-brand-400" />
            Download Cleaned Dataset
          </button>

          {onReanalyzeCleaned && (
            <button
              type="button"
              disabled={reanalyzing}
              onClick={() => onReanalyzeCleaned(cleanedExport.id)}
              className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-[#EAF6FF] px-4 py-2.5 text-xs font-semibold text-sky-800 transition-colors hover:bg-sky-100 disabled:opacity-60"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 text-sky-600 ${reanalyzing ? 'animate-spin' : ''}`}
              />
              {reanalyzing ? 'Starting Re-analysis...' : 'Re-analyze Cleaned Dataset'}
            </button>
          )}
        </div>
      </div>

      {/* Metrics Summary Grid */}
      <div className="mt-5 grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-6">
        <div className="rounded-xl border border-sky-100 bg-[#F6FBFF] p-3.5">
          <p className="text-[11px] font-medium text-ink-subtle">Corrections Approved</p>
          <p className="mt-1 text-xl font-bold text-[#101828]">
            {report.corrections_approved ?? cleanedExport.applied_corrections_count}
          </p>
        </div>

        <div className="rounded-xl border border-sky-100 bg-[#F6FBFF] p-3.5">
          <p className="text-[11px] font-medium text-ink-subtle">Corrections Applied</p>
          <p className="mt-1 text-xl font-bold text-[#101828]">
            {report.corrections_applied ?? cleanedExport.applied_corrections_count}
          </p>
        </div>

        <div className="rounded-xl border border-emerald-200/80 bg-emerald-50/50 p-3.5">
          <p className="text-[11px] font-medium text-emerald-800">Issues Resolved</p>
          <p className="mt-1 text-xl font-bold text-emerald-700">
            {report.issues_resolved_count ?? resolvedList.length}
          </p>
        </div>

        <div className="rounded-xl border border-amber-200/80 bg-amber-50/50 p-3.5">
          <p className="text-[11px] font-medium text-amber-800">Issues Remaining</p>
          <p className="mt-1 text-xl font-bold text-amber-700">
            {report.issues_remaining_count ?? remainingList.length}
          </p>
        </div>

        <div className="rounded-xl border border-sky-200/80 bg-[#EAF6FF]/70 p-3.5">
          <p className="text-[11px] font-medium text-sky-800">Newly Discovered</p>
          <p className="mt-1 text-xl font-bold text-sky-700">
            {report.newly_discovered_count ?? newlyDiscoveredList.length}
          </p>
        </div>

        <div className="rounded-xl border border-sky-200 bg-white p-3.5 shadow-sm">
          <p className="text-[11px] font-medium text-ink-subtle">Updated Quality Score</p>
          <div className="mt-1 flex items-baseline gap-1.5">
            <span className="text-xl font-bold text-[#101828]">
              {updatedScore ? updatedScore.overall_score : '—'}
            </span>
            {scoreDelta !== null && (
              <span
                className={`inline-flex items-center gap-0.5 text-[11px] font-semibold ${
                  scoreDelta >= 0 ? 'text-emerald-600' : 'text-amber-600'
                }`}
              >
                <TrendingUp className="h-3 w-3" />
                {scoreDelta >= 0 ? `+${scoreDelta}` : scoreDelta}
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Updated Dimension Scores */}
      {updatedScore && (
        <div className="mt-4 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
          {[
            { label: 'Completeness', val: updatedScore.completeness_score },
            { label: 'Uniqueness', val: updatedScore.uniqueness_score },
            { label: 'Validity', val: updatedScore.validity_score },
            { label: 'Consistency', val: updatedScore.consistency_score },
          ].map((dim) => (
            <div
              key={dim.label}
              className="flex items-center justify-between rounded-xl border border-sky-100 bg-[#F9FCFF] px-3.5 py-2 text-xs"
            >
              <span className="text-ink-muted">{dim.label}</span>
              <span className="font-mono font-bold text-[#101828]">{dim.val}%</span>
            </div>
          ))}
        </div>
      )}

      {/* Breakdown Lists: Resolved vs Remaining vs Newly Discovered */}
      <div className="mt-5 grid grid-cols-1 gap-4 lg:grid-cols-3">
        <div className="rounded-xl border border-emerald-100 bg-emerald-50/35 p-4">
          <p className="flex items-center gap-1.5 text-xs font-bold text-emerald-900">
            <CheckCircle2 className="h-3.5 w-3.5 text-emerald-600" />
            Issues Resolved ({resolvedList.length})
          </p>
          {resolvedList.length === 0 ? (
            <p className="mt-2 text-[11px] text-ink-subtle">No full issue categories resolved yet.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-[11px] text-emerald-900">
              {resolvedList.slice(0, 6).map((item, i) => (
                <li key={i} className="truncate">
                  &bull; {item.title}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-xl border border-amber-100 bg-amber-50/35 p-4">
          <p className="flex items-center gap-1.5 text-xs font-bold text-amber-900">
            <AlertCircle className="h-3.5 w-3.5 text-amber-600" />
            Issues Remaining ({remainingList.length})
          </p>
          {remainingList.length === 0 ? (
            <p className="mt-2 text-[11px] text-ink-subtle">Zero remaining known issues.</p>
          ) : (
            <ul className="mt-2 space-y-1 text-[11px] text-amber-900">
              {remainingList.slice(0, 6).map((item, i) => (
                <li key={i} className="truncate">
                  &bull; {item.title}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="rounded-xl border border-sky-200/80 bg-[#F4FAFF] p-4">
          <p className="flex items-center gap-1.5 text-xs font-bold text-sky-900">
            <Sparkles className="h-3.5 w-3.5 text-sky-600" />
            Newly Discovered ({newlyDiscoveredList.length})
          </p>
          {newlyDiscoveredList.length === 0 ? (
            <p className="mt-2 text-[11px] text-ink-subtle">
              No newly exposed issues detected on the cleaned dataset.
            </p>
          ) : (
            <ul className="mt-2 space-y-1 text-[11px] text-sky-900">
              {newlyDiscoveredList.slice(0, 6).map((item, i) => (
                <li key={i} className="truncate">
                  &bull; {item.title}
                </li>
              ))}
            </ul>
          )}
        </div>
      </div>

      <p className="mt-4 text-[11px] text-ink-subtle">
        Post-correction validation checks the cleaned dataset deterministically and never triggers an
        automatic correction cascade. Use <strong>Re-analyze Cleaned Dataset</strong> if you wish
        to run a separate explicit analysis on {report.dataset_version || 'this version'}.
      </p>
    </div>
  );
}
