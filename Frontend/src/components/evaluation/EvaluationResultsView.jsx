import React, { useMemo } from 'react';
import {
  AlertTriangle,
  BarChart3,
  CheckCircle2,
  Clock,
  Cpu,
  Database,
  Download,
  FileText,
  Gauge,
  GitCompare,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { formatDateTime } from '../../utils/formatters';

function pctLabel(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return 'Unavailable';
  return `${(Number(val) * 100).toFixed(1)}%`;
}

function numPctLabel(val) {
  if (val === null || val === undefined || Number.isNaN(Number(val))) return 'Unavailable';
  return `${Number(val).toFixed(2)}%`;
}

function formatBytes(bytes) {
  if (bytes === null || bytes === undefined || Number.isNaN(Number(bytes))) return 'N/A';
  const b = Number(bytes);
  if (b < 1024) return `${b} B`;
  if (b < 1024 * 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${(b / (1024 * 1024)).toFixed(2)} MB`;
}

function ConfusionMatrixCard({ title, matrix, labels }) {
  if (!Array.isArray(matrix) || matrix.length === 0) return null;
  const displayLabels =
    Array.isArray(labels) && labels.length === matrix.length
      ? labels
      : matrix.map((_, i) => `C${i}`);
  return (
    <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card">
      <h4 className="text-xs font-bold uppercase tracking-wider text-[#101828]">{title}</h4>
      <div className="mt-3 overflow-x-auto">
        <table className="min-w-full border-collapse text-center text-xs">
          <thead>
            <tr>
              <th className="border border-sky-100 bg-[#F5FAFF] px-2.5 py-1.5 text-left text-[11px] font-semibold text-ink-subtle">
                Actual \ Pred
              </th>
              {displayLabels.map((lbl) => (
                <th
                  key={lbl}
                  className="border border-sky-100 bg-[#F5FAFF] px-2.5 py-1.5 font-mono text-[11px] font-semibold text-[#101828]"
                >
                  {lbl}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row, rIdx) => (
              <tr key={rIdx}>
                <td className="border border-sky-100 bg-[#F5FAFF] px-2.5 py-1.5 text-left font-mono text-[11px] font-semibold text-[#101828]">
                  {displayLabels[rIdx]}
                </td>
                {row.map((cellVal, cIdx) => {
                  const isDiag = rIdx === cIdx;
                  return (
                    <td
                      key={cIdx}
                      className={`border border-sky-100 px-2.5 py-1.5 font-mono font-bold ${
                        isDiag
                          ? 'bg-emerald-50 text-emerald-800'
                          : cellVal > 0
                            ? 'bg-rose-50/70 text-rose-800'
                            : 'text-ink-muted'
                      }`}
                    >
                      {cellVal}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

export default function EvaluationResultsView({
  evaluation,
  activeSection,
  onSectionChange,
  onDownloadReport,
}) {
  const det = evaluation?.detection_metrics || {};
  const corr = evaluation?.correction_metrics || {};
  const pres = evaluation?.preservation_metrics || {};
  const eff = evaluation?.efficiency_metrics || {};
  const ml = evaluation?.model_performance_metrics || {};
  const modMetrics = evaluation?.modality_metrics || {};
  const limitations = evaluation?.limitations || [];
  const byModality = det?.by_modality || modMetrics?.detection_by_modality || {};
  const modalityKeys = Object.keys(byModality);
  const agentStates = evaluation?.agent_states || {};
  const pipelineAgents = evaluation?.pipeline_agents || Object.keys(agentStates);
  const isMultimodalView =
    evaluation?.dataset_type === 'multimodal' ||
    (evaluation?.detected_modalities || []).length > 1 ||
    modalityKeys.length > 1;

  const detAgentsList = useMemo(() => {
    const agentsMap = det?.agents || {};
    return Object.values(agentsMap);
  }, [det]);

  const detectionChartData = useMemo(() => {
    return detAgentsList
      .filter((a) => a.evaluated)
      .map((a) => ({
        name: a.label.replace(' Detection', ''),
        Precision: a.precision !== null && a.precision !== undefined ? Number((a.precision * 100).toFixed(1)) : 0,
        Recall: a.recall !== null && a.recall !== undefined ? Number((a.recall * 100).toFixed(1)) : 0,
        'F1-Score': a.f1_score !== null && a.f1_score !== undefined ? Number((a.f1_score * 100).toFixed(1)) : 0,
      }));
  }, [detAgentsList]);

  const efficiencyChartData = useMemo(() => {
    return (eff?.agent_timings || []).map((t) => ({
      name: t.label.replace(' Agent', ''),
      ms: Number(t.duration_ms || 0),
      share: t.share_pct,
    }));
  }, [eff]);

  const sizeComparisonData = useMemo(() => {
    return [...(eff?.size_comparison || [])]
      .reverse()
      .map((p) => ({
        label: `${p.dataset_name.slice(0, 12)} (${p.dataset_rows}r)`,
        rows: p.dataset_rows,
        ms: Number(p.total_processing_time_ms || 0),
        errors: p.errors_detected,
      }));
  }, [eff]);

  const mlChartData = useMemo(() => {
    if (!ml?.available || !ml?.comparison) return [];
    return Object.entries(ml.comparison).map(([k, v]) => ({
      metric: k.toUpperCase().replace('_', ' '),
      Before: v.before,
      After: v.after,
    }));
  }, [ml]);

  if (!evaluation) return null;

  const ov = det?.overall || {};

  const artifacts = evaluation.artifacts || evaluation.modality_metrics?.artifacts || {};
  const corruptedArtifactName = artifacts.corrupted_input_filename || evaluation.dataset_name;
  const cleanRefArtifactName = artifacts.clean_reference_filename || null;
  const cleanedOutArtifactName = artifacts.cleaned_output_filename || null;
  const hasComputedCorrectionAccuracy =
    Boolean(corr.available) && corr.correction_accuracy != null;

  const overviewCards = [
    {
      label: 'Detection Precision',
      value: det.available ? pctLabel(ov.precision) : 'Unavailable',
      sub: det.available ? `TP=${ov.tp ?? 0}, FP=${ov.fp ?? 0}` : 'Requires ground truth',
      icon: Gauge,
      accent: 'text-sky-700',
    },
    {
      label: 'Detection Recall',
      value: det.available ? pctLabel(ov.recall) : 'Unavailable',
      sub: det.available ? `TP=${ov.tp ?? 0}, FN=${ov.fn ?? 0}` : 'Requires ground truth',
      icon: BarChart3,
      accent: 'text-indigo-700',
    },
    {
      label: 'Detection F1-Score',
      value: det.available ? pctLabel(ov.f1_score) : 'Unavailable',
      sub: det.available ? `${ov.ground_truth_count ?? 0} GT errors` : 'Requires ground truth',
      icon: CheckCircle2,
      accent: 'text-violet-700',
    },
    {
      label: 'Correction Accuracy',
      value: hasComputedCorrectionAccuracy ? numPctLabel(corr.correction_accuracy) : 'Unavailable',
      sub: hasComputedCorrectionAccuracy
        ? `${corr.correct_corrections}/${corr.total_evaluated_corrections} applied correct`
        : corr.available
          ? 'Needs cleaned output'
          : `${corr.total_suggested_corrections || 0} suggested`,
      icon: ShieldCheck,
      accent: 'text-emerald-700',
    },
    {
      label: 'Data Preservation Rate',
      value: pres.available ? numPctLabel(pres.preservation_rate) : 'Unavailable',
      sub: pres.available
        ? `${pres.preserved_valid_cells}/${pres.total_original_valid_cells} valid cells`
        : 'Needs cleaned export',
      icon: Database,
      accent: 'text-teal-700',
    },
    {
      label: 'Processing Time',
      value: eff.available ? `${eff.total_processing_time_ms} ms` : 'Unavailable',
      sub: eff.available
        ? `${eff.dataset_rows} rows x ${eff.dataset_columns} cols${eff.peak_memory_mb != null ? ` · ${eff.peak_memory_mb} MB` : ''}`
        : '',
      icon: Clock,
      accent: 'text-[#101828]',
    },
  ];

  const effectiveSection =
    activeSection === 'multimodal' && !isMultimodalView ? 'detection' : activeSection;

  const sectionTabs = [
    { key: 'detection', label: 'Detection Performance' },
    { key: 'corrections', label: 'Correction Evaluation' },
    { key: 'preservation', label: 'Data Preservation' },
    { key: 'efficiency', label: 'Processing Efficiency' },
    { key: 'ml', label: 'ML Model Comparison' },
    ...(isMultimodalView ? [{ key: 'multimodal', label: 'Multimodal Results' }] : []),
  ];

  return (
    <div className="space-y-6">
      {/* Header + Report Download */}
      <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card sm:flex-row sm:items-center">
        <div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full bg-[#EAF6FF] px-3 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
              Evaluation #{evaluation.id}
            </span>
            {evaluation.dataset_type && (
              <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold uppercase text-indigo-800 ring-1 ring-indigo-200">
                {evaluation.dataset_type}
              </span>
            )}
            {(evaluation.detected_modalities || []).length > 1 && (
              <span className="rounded-full bg-sky-50 px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
                {evaluation.detected_modalities.join(' + ')}
              </span>
            )}
            {evaluation.pipeline_name && (
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-semibold text-slate-700">
                {evaluation.pipeline_name}
              </span>
            )}
            {(evaluation.evaluation_mode === 'completed_run' || evaluation.source_analysis_run_id != null) && (
              <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-emerald-800 ring-1 ring-emerald-200">
                Pipeline Run #{evaluation.source_analysis_run_id ?? evaluation.analysis_run_id}
                {(evaluation.source_cleaned_export_id ?? evaluation.cleaned_export_id) != null
                  ? ` · Export #${evaluation.source_cleaned_export_id ?? evaluation.cleaned_export_id}`
                  : ' · Uncleaned'}
              </span>
            )}
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                evaluation.has_ground_truth
                  ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                  : 'bg-amber-50 text-amber-800 ring-1 ring-amber-200'
              }`}
            >
              {evaluation.has_ground_truth
                ? `Ground-Truth Verified (${evaluation.annotation_source || 'verified'})`
                : 'No Ground Truth (Partial Metrics)'}
            </span>
          </div>
          <h2 className="mt-1.5 text-lg font-bold text-[#101828]">{evaluation.dataset_name}</h2>
          <p className="text-xs text-ink-subtle">
            {evaluation.dataset_rows} rows &times; {evaluation.dataset_columns} columns &bull; Evaluated{' '}
            {formatDateTime(evaluation.created_at)}
          </p>
          <div className="mt-2.5 flex flex-wrap gap-2 text-[11px]">
            <span className="rounded-lg border border-sky-200 bg-[#F5FAFF] px-2.5 py-1 font-medium text-[#101828]">
              <span className="font-semibold text-sky-800">Corrupted Input:</span>{' '}
              <span className="font-mono">{corruptedArtifactName}</span>
            </span>
            <span className="rounded-lg border border-emerald-200 bg-emerald-50/70 px-2.5 py-1 font-medium text-[#101828]">
              <span className="font-semibold text-emerald-800">Clean Reference:</span>{' '}
              <span className="font-mono">{cleanRefArtifactName || 'Not provided'}</span>
            </span>
            <span className="rounded-lg border border-violet-200 bg-violet-50/70 px-2.5 py-1 font-medium text-[#101828]">
              <span className="font-semibold text-violet-800">AI-Cleaned Output:</span>{' '}
              <span className="font-mono">{cleanedOutArtifactName || 'Not provided'}</span>
            </span>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={() => onDownloadReport(evaluation.id, 'markdown')}
            className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939]"
          >
            <Download className="h-3.5 w-3.5 text-brand-400" />
            Download Report (.md)
          </button>
          <button
            type="button"
            onClick={() => onDownloadReport(evaluation.id, 'json')}
            className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
          >
            <FileText className="h-3.5 w-3.5 text-sky-600" />
            Export JSON
          </button>
        </div>
      </div>

      {/* 6 Overview Cards */}
      <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-3 xl:grid-cols-6">
        {overviewCards.map((card) => {
          const Icon = card.icon;
          return (
            <div
              key={card.label}
              className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
            >
              <div className="flex items-center justify-between">
                <p className="text-[11px] font-semibold text-ink-subtle">{card.label}</p>
                <Icon className={`h-4 w-4 ${card.accent}`} />
              </div>
              <p className={`mt-2 font-mono text-xl font-bold ${card.accent}`}>{card.value}</p>
              <p className="mt-1 text-[11px] text-ink-muted">{card.sub}</p>
            </div>
          );
        })}
      </div>

      {/* Limitations / Unavailable Metrics Banner */}
      {limitations.length > 0 && (
        <div className="rounded-2xl border border-amber-200 bg-amber-50/75 p-4 shadow-card">
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
                Measured Limitations &amp; Unavailable Metrics
              </p>
              <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-amber-900">
                {limitations.map((lim, i) => (
                  <li key={i}>{lim}</li>
                ))}
              </ul>
            </div>
          </div>
        </div>
      )}

      {/* Parameter Navigation Tabs */}
      <div className="flex flex-wrap items-center gap-1.5 rounded-2xl border border-sky-200/80 bg-white/95 p-2 shadow-card">
        {sectionTabs.map((tab) => (
          <button
            key={tab.key}
            type="button"
            onClick={() => onSectionChange(tab.key)}
            className={`rounded-xl px-4 py-2 text-xs font-semibold transition-all ${
              effectiveSection === tab.key
                ? 'bg-[#101828] text-white shadow-sm'
                : 'text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Section 1: Detection Performance */}
      {effectiveSection === 'detection' && (
        <div className="space-y-5">
          {!det.available ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 text-center shadow-card">
              <Gauge className="mx-auto h-8 w-8 text-amber-500" />
              <h3 className="mt-2 text-sm font-bold text-[#101828]">
                Detection Metrics Unavailable Without Ground Truth
              </h3>
              <p className="mx-auto mt-1 max-w-xl text-xs text-ink-muted">{det.reason}</p>
            </div>
          ) : (
            <div className="space-y-5">
              {(det.partial_ground_truth || (det.inapplicable_issue_types || []).length > 0) && (
                <div className="rounded-2xl border border-sky-200 bg-[#F4FAFF] p-4 text-xs text-sky-900">
                  {det.partial_ground_truth && (
                    <p className="font-semibold">
                      Partial Ground Truth: annotations cover a subset of detected categories or modalities.
                    </p>
                  )}
                  {(det.inapplicable_issue_types || []).length > 0 && (
                    <p className="mt-1 text-sky-800">
                      Excluded inapplicable GT issue types for this modality:{' '}
                      <code>{det.inapplicable_issue_types.join(', ')}</code>
                    </p>
                  )}
                </div>
              )}

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6">
                <h3 className="text-sm font-bold text-[#101828]">
                  Precision, Recall &amp; F1-Score by Agent (%)
                </h3>
                <div className="mt-4 h-64 w-full">
                  {detectionChartData.length === 0 ? (
                    <div className="flex h-full items-center justify-center text-xs text-ink-subtle">
                      No evaluated ground-truth detection items.
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={detectionChartData}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                        <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} />
                        <YAxis domain={[0, 100]} tick={{ fontSize: 11, fill: '#667085' }} />
                        <Tooltip />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Bar dataKey="Precision" fill="#0EA5E9" radius={[6, 6, 0, 0]} />
                        <Bar dataKey="Recall" fill="#6366F1" radius={[6, 6, 0, 0]} />
                        <Bar dataKey="F1-Score" fill="#10B981" radius={[6, 6, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  )}
                </div>
              </div>

              <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6">
                <h3 className="text-sm font-bold text-[#101828]">TP / FP / FN Breakdown</h3>
                <div className="mt-4 overflow-x-auto">
                  <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                    <thead className="bg-[#F5FAFF] text-ink-subtle">
                      <tr>
                        <th className="px-3 py-2.5 font-semibold">Agent</th>
                        <th className="px-3 py-2.5 font-semibold">TP</th>
                        <th className="px-3 py-2.5 font-semibold">FP</th>
                        <th className="px-3 py-2.5 font-semibold">FN</th>
                        <th className="px-3 py-2.5 font-semibold">Precision</th>
                        <th className="px-3 py-2.5 font-semibold">Recall</th>
                        <th className="px-3 py-2.5 font-semibold">F1</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {detAgentsList.map((a) => (
                        <tr key={a.agent_key}>
                          <td className="px-3 py-2.5 font-semibold text-[#101828]">
                            {a.label}
                            {a.pre_existing_missing_count > 0 && (
                              <span className="ml-1.5 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                                {a.pre_existing_missing_count} pre-existing
                              </span>
                            )}
                            {a.pre_existing_outlier_count > 0 && (
                              <span className="ml-1.5 rounded-full bg-slate-100 px-2 py-0.5 text-[10px] font-medium text-slate-600">
                                {a.pre_existing_outlier_count} clean outliers
                              </span>
                            )}
                          </td>
                          <td className="px-3 py-2.5 font-mono text-emerald-700">{a.tp}</td>
                          <td className="px-3 py-2.5 font-mono text-rose-700">{a.fp}</td>
                          <td className="px-3 py-2.5 font-mono text-amber-700">{a.fn}</td>
                          <td className="px-3 py-2.5 font-mono">{a.evaluated ? pctLabel(a.precision) : 'N/A'}</td>
                          <td className="px-3 py-2.5 font-mono">{a.evaluated ? pctLabel(a.recall) : 'N/A'}</td>
                          <td className="px-3 py-2.5 font-mono font-bold">{a.evaluated ? pctLabel(a.f1_score) : 'N/A'}</td>
                        </tr>
                      ))}
                      <tr className="bg-[#F5FAFF] font-bold">
                        <td className="px-3 py-2.5 text-[#101828]">Overall Detection</td>
                        <td className="px-3 py-2.5 font-mono text-emerald-700">{ov.tp}</td>
                        <td className="px-3 py-2.5 font-mono text-rose-700">{ov.fp}</td>
                        <td className="px-3 py-2.5 font-mono text-amber-700">{ov.fn}</td>
                        <td className="px-3 py-2.5 font-mono">{pctLabel(ov.precision)}</td>
                        <td className="px-3 py-2.5 font-mono">{pctLabel(ov.recall)}</td>
                        <td className="px-3 py-2.5 font-mono">{pctLabel(ov.f1_score)}</td>
                      </tr>
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

              {(det.pre_existing_missing?.total ?? 0) > 0 && (
                <div className="rounded-2xl border border-sky-200/80 bg-[#F8FBFF] p-5 shadow-card">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-[#101828]">
                        Pre-Existing Missing Values (Excluded from Detection False Positives)
                      </h3>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        Missing in both Clean Reference and Corrupted Input; detected by Missing Value Agent (
                        {det.pre_existing_missing.raw_missing_detected_total} total) but not counted as injected error
                        False Positives.
                      </p>
                    </div>
                    <span className="rounded-full bg-sky-100 px-3 py-1 font-mono text-xs font-bold text-sky-900">
                      {det.pre_existing_missing.total} pre-existing
                    </span>
                  </div>
                  {Object.keys(det.pre_existing_missing.by_column || {}).length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-2 text-xs">
                      {Object.entries(det.pre_existing_missing.by_column).map(([col, cnt]) => (
                        <span
                          key={col}
                          className="rounded-lg border border-sky-200 bg-white px-3 py-1.5 font-mono font-semibold text-[#101828]"
                        >
                          {col}: {cnt}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

              {(det.pre_existing_outliers?.total ?? 0) > 0 && (
                <div className="rounded-2xl border border-indigo-200/80 bg-[#F8FAFF] p-5 shadow-card">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <div>
                      <h3 className="text-sm font-bold text-[#101828]">
                        Legitimate Statistical Outliers (Excluded from Anomaly False Positives)
                      </h3>
                      <p className="mt-0.5 text-xs text-ink-muted">
                        Extreme observations identical to the Clean Reference Dataset; surfaced in the Anomalies tab (
                        {det.pre_existing_outliers.raw_anomalies_detected_total} total) but not counted as injected
                        corruption False Positives.
                      </p>
                    </div>
                    <span className="rounded-full bg-indigo-100 px-3 py-1 font-mono text-xs font-bold text-indigo-900">
                      {det.pre_existing_outliers.total} clean outliers
                    </span>
                  </div>
                  {Object.keys(det.pre_existing_outliers.by_column || {}).length > 0 && (
                    <div className="mt-3 flex flex-wrap gap-2 text-xs">
                      {Object.entries(det.pre_existing_outliers.by_column).map(([col, cnt]) => (
                        <span
                          key={col}
                          className="rounded-lg border border-indigo-200 bg-white px-3 py-1.5 font-mono font-semibold text-[#101828]"
                        >
                          {col}: {cnt}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              )}

            {modalityKeys.length > 0 && (
              <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
                <h3 className="text-sm font-bold text-[#101828]">Modality-Wise Detection Breakdown</h3>
                <div className="mt-3 overflow-x-auto">
                  <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                    <thead className="bg-[#F5FAFF] text-ink-subtle">
                      <tr>
                        <th className="px-3 py-2 font-semibold">Modality</th>
                        <th className="px-3 py-2 font-semibold">TP</th>
                        <th className="px-3 py-2 font-semibold">FP</th>
                        <th className="px-3 py-2 font-semibold">FN</th>
                        <th className="px-3 py-2 font-semibold">Precision</th>
                        <th className="px-3 py-2 font-semibold">Recall</th>
                        <th className="px-3 py-2 font-semibold">F1</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {modalityKeys.map((mod) => {
                        const mrow = byModality[mod] || {};
                        return (
                          <tr key={mod}>
                            <td className="px-3 py-2 font-semibold uppercase text-[#101828]">{mod}</td>
                            <td className="px-3 py-2 font-mono text-emerald-700">{mrow.tp ?? 0}</td>
                            <td className="px-3 py-2 font-mono text-rose-700">{mrow.fp ?? 0}</td>
                            <td className="px-3 py-2 font-mono text-amber-700">{mrow.fn ?? 0}</td>
                            <td className="px-3 py-2 font-mono">{pctLabel(mrow.precision)}</td>
                            <td className="px-3 py-2 font-mono">{pctLabel(mrow.recall)}</td>
                            <td className="px-3 py-2 font-mono font-bold">{pctLabel(mrow.f1_score)}</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
          )}
        </div>
      )}

      {/* Section 2: Correction Evaluation */}
      {effectiveSection === 'corrections' && (
        <div className="space-y-5">
          {!corr.available ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 text-center shadow-card">
              <ShieldCheck className="mx-auto h-8 w-8 text-amber-500" />
              <h3 className="mt-2 text-sm font-bold text-[#101828]">
                Correction Accuracy Unavailable Without Ground Truth
              </h3>
              <p className="mx-auto mt-1 max-w-xl text-xs text-ink-muted">{corr.reason}</p>
            </div>
          ) : (
            <>
              {!hasComputedCorrectionAccuracy && corr.reason && (
                <div className="rounded-2xl border border-amber-200/80 bg-amber-50/70 px-4 py-3 text-xs text-amber-900">
                  <span className="font-semibold">Correction Accuracy Unavailable:</span> {corr.reason}
                </div>
              )}
              <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-5">
                {[
                  { label: 'Total Evaluated Corrections', value: corr.total_evaluated_corrections, accent: 'text-[#101828]' },
                  {
                    label: 'Correction Accuracy (Clean Ref)',
                    value: hasComputedCorrectionAccuracy ? numPctLabel(corr.correction_accuracy) : 'Unavailable',
                    accent: 'text-emerald-700',
                  },
                  {
                    label: 'User Approval Rate',
                    value: corr.approval_rate_pct != null ? numPctLabel(corr.approval_rate_pct) : 'N/A',
                    accent: 'text-sky-700',
                  },
                  { label: 'Incorrect Corrections', value: corr.incorrect_corrections_count, accent: 'text-rose-700' },
                  { label: 'Unresolved GT Errors', value: corr.unresolved_errors_count, accent: 'text-amber-700' },
                ].map((c) => (
                  <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
                    <p className="text-[11px] font-semibold text-ink-subtle">{c.label}</p>
                    <p className={`mt-1 font-mono text-xl font-bold ${c.accent}`}>{c.value}</p>
                  </div>
                ))}
              </div>

              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
                  <h3 className="text-sm font-bold text-[#101828]">By Agent &amp; Suggested vs Applied</h3>
                  <p className="mt-0.5 text-xs text-ink-subtle">
                    Applied Accuracy: {numPctLabel(corr.correction_accuracy)} &bull; Suggested Accuracy:{' '}
                    {numPctLabel(corr.suggested_accuracy)}
                  </p>
                  <div className="mt-3 overflow-x-auto">
                    <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                      <thead className="bg-[#F5FAFF] text-ink-subtle">
                        <tr>
                          <th className="px-3 py-2 font-semibold">Agent</th>
                          <th className="px-3 py-2 font-semibold">Suggested</th>
                          <th className="px-3 py-2 font-semibold">Applied</th>
                          <th className="px-3 py-2 font-semibold">Correct</th>
                          <th className="px-3 py-2 font-semibold">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {Object.entries(corr.by_agent || {}).map(([agent, row]) => (
                          <tr key={agent}>
                            <td className="px-3 py-2 font-mono font-semibold">{agent}</td>
                            <td className="px-3 py-2 font-mono">{row.suggested}</td>
                            <td className="px-3 py-2 font-mono">{row.applied}</td>
                            <td className="px-3 py-2 font-mono text-emerald-700">{row.correct}</td>
                            <td className="px-3 py-2 font-mono font-bold">
                              {row.accuracy_pct !== null ? `${row.accuracy_pct}%` : 'N/A'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>

                <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
                  <h3 className="text-sm font-bold text-[#101828]">By Correction Type</h3>
                  <div className="mt-3 overflow-x-auto">
                    <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                      <thead className="bg-[#F5FAFF] text-ink-subtle">
                        <tr>
                          <th className="px-3 py-2 font-semibold">Type</th>
                          <th className="px-3 py-2 font-semibold">Suggested</th>
                          <th className="px-3 py-2 font-semibold">Applied</th>
                          <th className="px-3 py-2 font-semibold">Correct</th>
                          <th className="px-3 py-2 font-semibold">Accuracy</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-100">
                        {Object.entries(corr.by_correction_type || {}).map(([ctype, row]) => (
                          <tr key={ctype}>
                            <td className="px-3 py-2 font-mono font-semibold">{ctype}</td>
                            <td className="px-3 py-2 font-mono">{row.suggested}</td>
                            <td className="px-3 py-2 font-mono">{row.applied}</td>
                            <td className="px-3 py-2 font-mono text-emerald-700">{row.correct}</td>
                            <td className="px-3 py-2 font-mono font-bold">
                              {row.accuracy_pct !== null ? `${row.accuracy_pct}%` : 'N/A'}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              </div>

              {corr.duplicate_correction_metrics &&
                (corr.duplicate_correction_metrics.total_gt_duplicate_groups > 0 ||
                  corr.duplicate_correction_metrics.evaluated_groups > 0) && (
                  <div className="rounded-2xl border border-sky-200/80 bg-[#F5FAFF]/80 p-4 shadow-card">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <p className="text-xs font-bold uppercase tracking-wider text-sky-900">
                        Duplicate Correction Accuracy (Evaluated Separately)
                      </p>
                      <span className="rounded-full bg-white px-2.5 py-0.5 font-mono text-xs font-bold text-[#101828] ring-1 ring-sky-200">
                        {numPctLabel(corr.duplicate_correction_metrics.accuracy_pct)}
                      </span>
                    </div>
                    <div className="mt-2 flex flex-wrap gap-4 text-xs text-ink-muted">
                      <span>
                        GT Groups: <strong className="font-mono text-[#101828]">{corr.duplicate_correction_metrics.total_gt_duplicate_groups}</strong>
                      </span>
                      <span>
                        Correctly Deduplicated: <strong className="font-mono text-emerald-700">{corr.duplicate_correction_metrics.correctly_deduplicated_groups}</strong>
                      </span>
                      <span>
                        Redundant Rows Removed: <strong className="font-mono text-emerald-700">{corr.duplicate_correction_metrics.correctly_removed_rows}</strong>
                      </span>
                      {corr.duplicate_correction_metrics.incorrect_or_unremoved_groups > 0 && (
                        <span>
                          Incomplete/Unremoved: <strong className="font-mono text-rose-700">{corr.duplicate_correction_metrics.incorrect_or_unremoved_groups}</strong>
                        </span>
                      )}
                    </div>
                  </div>
                )}

              {(corr.incorrect_corrections?.length > 0 || corr.unresolved_errors?.length > 0) && (
                <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                  {corr.incorrect_corrections?.length > 0 && (
                    <div className="rounded-2xl border border-rose-200 bg-white p-5 shadow-card">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-rose-800">
                        Incorrect Corrections ({corr.incorrect_corrections_count})
                      </h4>
                      <div className="mt-3 max-h-56 overflow-auto text-xs">
                        {corr.incorrect_corrections.map((item, idx) => (
                          <div key={idx} className="border-b border-rose-100 py-2">
                            <span className="font-mono font-semibold">
                              {item.record_id ? `ID ${item.record_id}` : ''}
                              {item.record_id && item.row_number ? ' · ' : ''}
                              {item.row_number ? `Row ${item.row_number}` : item.asset_path || 'Item'} &bull;{' '}
                              {item.column_name || item.asset_path || 'Record'}
                            </span>
                            <p className="text-ink-muted">
                              Applied: <code>{item.corrected_value}</code> | Expected:{' '}
                              <code>{item.expected_value}</code>
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                  {corr.unresolved_errors?.length > 0 && (
                    <div className="rounded-2xl border border-amber-200 bg-white p-5 shadow-card">
                      <h4 className="text-xs font-bold uppercase tracking-wider text-amber-800">
                        Unresolved Ground-Truth Errors ({corr.unresolved_errors_count})
                      </h4>
                      <div className="mt-3 max-h-56 overflow-auto text-xs">
                        {corr.unresolved_errors.map((item, idx) => (
                          <div key={idx} className="border-b border-amber-100 py-2">
                            <span className="font-mono font-semibold">
                              [{item.error_type}]{' '}
                              {item.row_number ? `Row ${item.row_number}` : item.asset_path || 'Item'} &bull;{' '}
                              {item.column_name || item.asset_path || 'Record'}
                            </span>
                            <p className="text-ink-muted">
                              Corrupted: <code>{item.corrupted_value ?? 'null'}</code> | Expected:{' '}
                              <code>{item.expected_value ?? '—'}</code>
                            </p>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* Section 3: Data Preservation */}
      {effectiveSection === 'preservation' && (
        <div className="space-y-5">
          {!pres.available ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 text-center shadow-card">
              <Database className="mx-auto h-8 w-8 text-amber-500" />
              <h3 className="mt-2 text-sm font-bold text-[#101828]">
                Data Preservation Evaluation Unavailable
              </h3>
              <p className="mx-auto mt-1 max-w-xl text-xs text-ink-muted">{pres.reason}</p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-4">
                {[
                  {
                    label: 'Original Valid Records',
                    value: pres.total_original_valid_rows,
                    sub: `${pres.total_original_valid_cells} valid cells`,
                    accent: 'text-[#101828]',
                  },
                  {
                    label: 'Preserved Valid Records',
                    value: pres.preserved_valid_rows,
                    sub: `${pres.preserved_valid_cells} valid cells preserved`,
                    accent: 'text-emerald-700',
                  },
                  {
                    label: 'Modified Valid Cells',
                    value: pres.modified_valid_cells_count,
                    sub: 'Accidental/unnecessary edits',
                    accent: pres.modified_valid_cells_count > 0 ? 'text-rose-700' : 'text-emerald-700',
                  },
                  {
                    label: 'Unintended Deleted Rows',
                    value: pres.unintended_deleted_rows_count,
                    sub: `Preservation Rate: ${numPctLabel(pres.preservation_rate)}`,
                    accent: pres.unintended_deleted_rows_count > 0 ? 'text-rose-700' : 'text-emerald-700',
                  },
                ].map((c) => (
                  <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
                    <p className="text-[11px] font-semibold text-ink-subtle">{c.label}</p>
                    <p className={`mt-1 font-mono text-2xl font-bold ${c.accent}`}>{c.value}</p>
                    <p className="mt-1 text-[11px] text-ink-muted">{c.sub}</p>
                  </div>
                ))}
              </div>

              {pres.modified_valid_cells?.length > 0 && (
                <div className="rounded-2xl border border-rose-200 bg-white p-5 shadow-card">
                  <h4 className="text-xs font-bold uppercase tracking-wider text-rose-800">
                    Accidentally Modified Valid Cells
                  </h4>
                  <div className="mt-3 max-h-60 overflow-auto text-xs">
                    {pres.modified_valid_cells.map((m, idx) => (
                      <div key={idx} className="border-b border-rose-100 py-2 font-mono">
                        {m.record_id ? `ID ${m.record_id} · ` : ''}Row {m.row_number} &bull; {m.column_name}:{' '}
                        {m.original_value} &rarr; {m.cleaned_value}
                        {m.is_pre_existing_missing ? ' (pre-existing missing imputed)' : ''}
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {(pres.record_alignment ||
                pres.unintended_deleted_records?.length > 0 ||
                pres.correctly_removed_records?.length > 0 ||
                pres.added_records?.length > 0 ||
                pres.ambiguous_matches?.length > 0) && (
                <div className="rounded-2xl border border-sky-200/80 bg-white p-5 shadow-card">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <h4 className="text-xs font-bold uppercase tracking-wider text-sky-900">
                      Record Alignment &amp; Structural Changes
                    </h4>
                    <div className="flex flex-wrap items-center gap-2">
                      {pres.record_alignment?.alignment_mode && (
                        <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-indigo-800">
                          Strategy: {pres.record_alignment.alignment_mode}
                          {pres.record_alignment.alignment_accuracy != null
                            ? ` (${pres.record_alignment.alignment_accuracy}%)`
                            : ''}
                        </span>
                      )}
                      {pres.record_alignment?.key_columns?.length > 0 && (
                        <span className="rounded-full bg-sky-50 px-2.5 py-0.5 font-mono text-[11px] font-semibold text-sky-800">
                          Key: {pres.record_alignment.key_columns.join(', ')}
                          {pres.record_alignment.reordered ? ' (reordered rows aligned)' : ''}
                        </span>
                      )}
                    </div>
                  </div>
                  <div className="mt-3 grid grid-cols-2 gap-2.5 text-xs sm:grid-cols-5">
                    <div className="rounded-xl bg-emerald-50/70 px-3 py-2">
                      <p className="text-[10px] font-semibold uppercase text-emerald-800">Correctly Removed</p>
                      <p className="font-mono text-sm font-bold text-emerald-900">
                        {pres.correctly_removed_records_count ?? 0}
                      </p>
                    </div>
                    <div className="rounded-xl bg-rose-50/70 px-3 py-2">
                      <p className="text-[10px] font-semibold uppercase text-rose-800">Unintended Deletions</p>
                      <p className="font-mono text-sm font-bold text-rose-900">
                        {pres.unintended_deleted_rows_count ?? 0}
                      </p>
                    </div>
                    <div className="rounded-xl bg-amber-50/70 px-3 py-2">
                      <p className="text-[10px] font-semibold uppercase text-amber-800">Newly Added</p>
                      <p className="font-mono text-sm font-bold text-amber-900">
                        {pres.newly_added_records_count ?? pres.added_records_count ?? 0}
                      </p>
                    </div>
                    <div className="rounded-xl bg-slate-100 px-3 py-2">
                      <p className="text-[10px] font-semibold uppercase text-slate-700">Unmatched</p>
                      <p className="font-mono text-sm font-bold text-slate-900">
                        {pres.unmatched_records_count ?? 0}
                      </p>
                    </div>
                    <div className="rounded-xl bg-violet-50/70 px-3 py-2">
                      <p className="text-[10px] font-semibold uppercase text-violet-800">Ambiguous Matches</p>
                      <p className="font-mono text-sm font-bold text-violet-900">
                        {pres.ambiguous_matches_count ?? 0}
                      </p>
                    </div>
                  </div>
                  {(pres.unintended_deleted_records?.length > 0 || pres.added_records?.length > 0 || pres.ambiguous_matches?.length > 0) && (
                    <div className="mt-3 grid grid-cols-1 gap-4 sm:grid-cols-2 text-xs">
                      {pres.unintended_deleted_records?.length > 0 && (
                        <div>
                          <p className="font-semibold text-rose-800">
                            Deleted Records ({pres.unintended_deleted_rows_count})
                          </p>
                          <div className="mt-1 max-h-40 overflow-auto font-mono text-ink-muted">
                            {pres.unintended_deleted_records.map((d, idx) => (
                              <div key={idx} className="border-b border-rose-100 py-1">
                                {d.record_id ? `ID ${d.record_id} · ` : ''}Row {d.row_number}
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      {pres.added_records?.length > 0 && (
                        <div>
                          <p className="font-semibold text-amber-800">
                            Added / Unexpected Records ({pres.added_records_count ?? pres.added_records.length})
                          </p>
                          <div className="mt-1 max-h-40 overflow-auto font-mono text-ink-muted">
                            {pres.added_records.map((a, idx) => (
                              <div key={idx} className="border-b border-amber-100 py-1">
                                {a.record_id ? `ID ${a.record_id} · ` : ''}Cleaned Row {a.cleaned_row_number} ({a.reason})
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                      {pres.ambiguous_matches?.length > 0 && (
                        <div className="sm:col-span-2">
                          <p className="font-semibold text-violet-800">
                            Ambiguous Alignment Ties ({pres.ambiguous_matches_count})
                          </p>
                          <div className="mt-1 max-h-32 overflow-auto font-mono text-ink-muted">
                            {pres.ambiguous_matches.map((am, idx) => (
                              <div key={idx} className="border-b border-violet-100 py-1">
                                Row {am.original_row_number} &harr; Cleaned {(am.candidate_cleaned_rows || []).join(', ')} ({am.reason})
                              </div>
                            ))}
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* Section 4: Processing Efficiency */}
      {effectiveSection === 'efficiency' && (
        <div className="space-y-5">
          {!eff.available && eff.reason && (
            <div className="rounded-2xl border border-amber-200 bg-amber-50/75 p-4 text-xs text-amber-900">
              <p className="font-semibold">Persisted Execution Telemetry Unavailable</p>
              <p className="mt-0.5">{eff.reason}</p>
            </div>
          )}
          <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-3 lg:grid-cols-6">
            {[
              {
                label: 'Wall-Clock Time',
                value: eff.available
                  ? `${eff.parallel_wall_time_ms ?? eff.total_processing_time_ms} ms`
                  : 'Unavailable',
              },
              {
                label: 'Python Heap Peak',
                value: (eff.heap_memory_mb ?? eff.peak_memory_mb) != null
                  ? `${eff.heap_memory_mb ?? eff.peak_memory_mb} MB`
                  : 'Unavailable',
              },
              {
                label: 'Process Memory (RSS)',
                value: eff.process_memory_mb != null ? `${eff.process_memory_mb} MB` : 'Unavailable',
              },
              {
                label: 'Dataset Size',
                value: eff.dataset_size_bytes != null ? formatBytes(eff.dataset_size_bytes) : `${eff.items_processed ?? eff.dataset_rows} items`,
              },
              { label: 'Errors Detected', value: eff.errors_detected },
              {
                label: 'Failed Agents',
                value: (eff.failed_agents || []).length,
              },
            ].map((c) => (
              <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
                <p className="text-[11px] font-semibold text-ink-subtle">{c.label}</p>
                <p className="mt-1 font-mono text-xl font-bold text-[#101828]">{c.value}</p>
              </div>
            ))}
          </div>

          {(eff.failed_agents || []).length > 0 && (
            <div className="rounded-2xl border border-rose-200 bg-rose-50/75 p-4 text-xs text-rose-900">
              <p className="font-bold uppercase tracking-wider text-rose-800">
                Agent Execution Errors ({eff.failed_agents.join(', ')})
              </p>
              {(eff.execution_errors || []).length > 0 && (
                <ul className="mt-1.5 list-disc space-y-0.5 pl-4">
                  {eff.execution_errors.map((errItem, idx) => (
                    <li key={idx}>
                      <strong>{errItem.agent}:</strong> {errItem.error}
                    </li>
                  ))}
                </ul>
              )}
            </div>
          )}

          <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
              <h3 className="text-sm font-bold text-[#101828]">Agent-Wise Execution Time (ms)</h3>
              <div className="mt-4 h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={efficiencyChartData}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                    <XAxis dataKey="name" tick={{ fontSize: 10, fill: '#475467' }} />
                    <YAxis tick={{ fontSize: 11, fill: '#667085' }} />
                    <Tooltip formatter={(v) => [`${v} ms`, 'Execution Time']} />
                    <Bar dataKey="ms" fill="#0EA5E9" radius={[6, 6, 0, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
              <h3 className="text-sm font-bold text-[#101828]">
                Processing Time Across Evaluated Dataset Sizes
              </h3>
              <div className="mt-4 h-64 w-full">
                {sizeComparisonData.length === 0 ? (
                  <div className="flex h-full items-center justify-center text-xs text-ink-subtle">
                    Run additional evaluations to compare across dataset sizes.
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={sizeComparisonData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                      <XAxis dataKey="label" tick={{ fontSize: 10, fill: '#475467' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#667085' }} />
                      <Tooltip formatter={(v) => [`${v} ms`, 'Total Time']} />
                      <Bar dataKey="ms" fill="#101828" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Section 5: Downstream ML Performance */}
      {effectiveSection === 'ml' && (
        <div className="space-y-5">
          {!ml.available ? (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 text-center shadow-card">
              <Cpu className="mx-auto h-8 w-8 text-amber-500" />
              <h3 className="mt-2 text-sm font-bold text-[#101828]">
                Downstream ML Comparison Not Available
              </h3>
              <p className="mx-auto mt-1 max-w-xl text-xs text-ink-muted">{ml.reason}</p>
            </div>
          ) : (
            <>
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
              <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6">
                <div className="flex items-center justify-between">
                  <div>
                    <h3 className="text-sm font-bold text-[#101828]">
                      Before vs After Cleaning ({ml.task_type})
                    </h3>
                    <p className="text-xs text-ink-subtle">
                      Target: <code>{ml.target_column}</code> &bull; {ml.train_samples} train /{' '}
                      {ml.test_samples} test (zero-leakage split)
                    </p>
                  </div>
                  <GitCompare className="h-4 w-4 text-sky-600" />
                </div>
                <div className="mt-4 h-64 w-full">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={mlChartData}>
                      <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                      <XAxis dataKey="metric" tick={{ fontSize: 11, fill: '#475467' }} />
                      <YAxis tick={{ fontSize: 11, fill: '#667085' }} />
                      <Tooltip />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="Before" fill="#94A3B8" radius={[6, 6, 0, 0]} />
                      <Bar dataKey="After" fill="#0EA5E9" radius={[6, 6, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6">
                <h3 className="text-sm font-bold text-[#101828]">Metric Comparison</h3>
                <p className="mt-1 text-xs text-ink-muted">{ml.summary}</p>
                <div className="mt-4 overflow-x-auto">
                  <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                    <thead className="bg-[#F5FAFF] text-ink-subtle">
                      <tr>
                        <th className="px-3 py-2.5 font-semibold">Metric</th>
                        <th className="px-3 py-2.5 font-semibold">Before Cleaning</th>
                        <th className="px-3 py-2.5 font-semibold">After Cleaning</th>
                        <th className="px-3 py-2.5 font-semibold">Change</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-100">
                      {Object.entries(ml.comparison || {}).map(([k, row]) => (
                        <tr key={k}>
                          <td className="px-3 py-2.5 font-mono font-semibold uppercase">{k}</td>
                          <td className="px-3 py-2.5 font-mono">{row.before}</td>
                          <td className="px-3 py-2.5 font-mono font-bold">{row.after}</td>
                          <td className="px-3 py-2.5 font-mono">
                            <span
                              className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ${
                                row.delta === 0
                                  ? 'bg-slate-100 text-slate-700'
                                  : row.improved
                                    ? 'bg-emerald-50 text-emerald-700'
                                    : 'bg-rose-50 text-rose-700'
                              }`}
                            >
                              {row.delta !== 0 &&
                                (row.improved ? (
                                  <TrendingUp className="h-3 w-3" />
                                ) : (
                                  <TrendingDown className="h-3 w-3" />
                                ))}
                              {row.delta >= 0 ? `+${row.delta}` : row.delta}
                              {row.pct_change !== null ? ` (${row.pct_change >= 0 ? '+' : ''}${row.pct_change}%)` : ''}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>

            {(ml.before_confusion_matrix || ml.after_confusion_matrix || ml.confusion_matrix) && (
              <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
                <ConfusionMatrixCard
                  title="Before Cleaning Confusion Matrix"
                  matrix={ml.before_confusion_matrix}
                  labels={ml.class_labels}
                />
                <ConfusionMatrixCard
                  title="After Cleaning Confusion Matrix"
                  matrix={ml.after_confusion_matrix || ml.confusion_matrix}
                  labels={ml.class_labels}
                />
              </div>
            )}
            </>
          )}
        </div>
      )}

      {/* Section 6: Multimodal Results */}
      {effectiveSection === 'multimodal' && isMultimodalView && (
        <div className="space-y-5">
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
            <h3 className="text-sm font-bold text-[#101828]">
              Multimodal Pipeline &amp; Modality Breakdown
            </h3>
            <p className="mt-1 text-xs text-ink-muted">
              Modalities detected: <strong>{(evaluation.detected_modalities || []).join(', ') || evaluation.dataset_type}</strong> &bull; Pipeline:{' '}
              <strong>{evaluation.pipeline_name || 'Multimodal Pipeline'}</strong>
            </p>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-3">
              {Object.entries(modMetrics.issue_counts_by_modality || {}).map(([mod, cnt]) => (
                <div key={mod} className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
                  <p className="text-[11px] font-semibold uppercase text-ink-subtle">{mod} Issues</p>
                  <p className="mt-1 font-mono text-2xl font-bold text-[#101828]">{cnt}</p>
                </div>
              ))}
            </div>
          </div>

          {modalityKeys.length > 0 && (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
              <h3 className="text-sm font-bold text-[#101828]">Per-Modality Ground-Truth Scores</h3>
              <div className="mt-3 overflow-x-auto">
                <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                  <thead className="bg-[#F5FAFF] text-ink-subtle">
                    <tr>
                      <th className="px-3 py-2 font-semibold">Modality</th>
                      <th className="px-3 py-2 font-semibold">TP</th>
                      <th className="px-3 py-2 font-semibold">FP</th>
                      <th className="px-3 py-2 font-semibold">FN</th>
                      <th className="px-3 py-2 font-semibold">Precision</th>
                      <th className="px-3 py-2 font-semibold">Recall</th>
                      <th className="px-3 py-2 font-semibold">F1</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {modalityKeys.map((mod) => {
                      const mrow = byModality[mod] || {};
                      return (
                        <tr key={mod}>
                          <td className="px-3 py-2 font-semibold uppercase text-[#101828]">{mod}</td>
                          <td className="px-3 py-2 font-mono text-emerald-700">{mrow.tp ?? 0}</td>
                          <td className="px-3 py-2 font-mono text-rose-700">{mrow.fp ?? 0}</td>
                          <td className="px-3 py-2 font-mono text-amber-700">{mrow.fn ?? 0}</td>
                          <td className="px-3 py-2 font-mono">{pctLabel(mrow.precision)}</td>
                          <td className="px-3 py-2 font-mono">{pctLabel(mrow.recall)}</td>
                          <td className="px-3 py-2 font-mono font-bold">{pctLabel(mrow.f1_score)}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {pipelineAgents.length > 0 && (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
              <h3 className="text-sm font-bold text-[#101828]">Executed Modality Agents</h3>
              <div className="mt-3 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
                {pipelineAgents.map((name) => {
                  const info = agentStates[name] || {};
                  return (
                    <div key={name} className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-3.5 text-xs">
                      <p className="font-semibold text-[#101828]">{name}</p>
                      <p className="mt-1 text-ink-muted">
                        Status: <strong className="capitalize">{info.status || 'completed'}</strong>
                        {info.issues_found != null ? ` · Findings: ${info.issues_found}` : ''}
                        {info.duration_ms != null ? ` · ${info.duration_ms} ms` : ''}
                      </p>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
