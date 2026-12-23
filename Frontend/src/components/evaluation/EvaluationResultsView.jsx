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
  const limitations = evaluation?.limitations || [];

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
      value: corr.available ? numPctLabel(corr.correction_accuracy) : 'Unavailable',
      sub: corr.available
        ? `${corr.correct_corrections}/${corr.total_evaluated_corrections} applied correct`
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

  const sectionTabs = [
    { key: 'detection', label: 'Detection Performance' },
    { key: 'corrections', label: 'Correction Evaluation' },
    { key: 'preservation', label: 'Data Preservation' },
    { key: 'efficiency', label: 'Processing Efficiency' },
    { key: 'ml', label: 'ML Model Comparison' },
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
            <span
              className={`rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                evaluation.has_ground_truth
                  ? 'bg-emerald-50 text-emerald-700 ring-1 ring-emerald-200'
                  : 'bg-amber-50 text-amber-800 ring-1 ring-amber-200'
              }`}
            >
              {evaluation.has_ground_truth ? 'Ground-Truth Verified' : 'No Ground Truth (Partial Metrics)'}
            </span>
          </div>
          <h2 className="mt-1.5 text-lg font-bold text-[#101828]">{evaluation.dataset_name}</h2>
          <p className="text-xs text-ink-subtle">
            {evaluation.dataset_rows} rows &times; {evaluation.dataset_columns} columns &bull; Evaluated{' '}
            {formatDateTime(evaluation.created_at)}
          </p>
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
              activeSection === tab.key
                ? 'bg-[#101828] text-white shadow-sm'
                : 'text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
            }`}
          >
            {tab.label}
          </button>
        ))}
      </div>

      {/* Section 1: Detection Performance */}
      {activeSection === 'detection' && (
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
                          <td className="px-3 py-2.5 font-semibold text-[#101828]">{a.label}</td>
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
          )}
        </div>
      )}

      {/* Section 2: Correction Evaluation */}
      {activeSection === 'corrections' && (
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
              <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-4">
                {[
                  { label: 'Total Evaluated Corrections', value: corr.total_evaluated_corrections, accent: 'text-[#101828]' },
                  { label: 'Correct Corrections', value: corr.correct_corrections, accent: 'text-emerald-700' },
                  { label: 'Incorrect Corrections', value: corr.incorrect_corrections_count, accent: 'text-rose-700' },
                  { label: 'Unresolved GT Errors', value: corr.unresolved_errors_count, accent: 'text-amber-700' },
                ].map((c) => (
                  <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
                    <p className="text-[11px] font-semibold text-ink-subtle">{c.label}</p>
                    <p className={`mt-1 font-mono text-2xl font-bold ${c.accent}`}>{c.value}</p>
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
                              Row {item.row_number} &bull; {item.column_name || 'Row'}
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
                              [{item.error_type}] Row {item.row_number} &bull; {item.column_name || 'Row'}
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
      {activeSection === 'preservation' && (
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
                        Row {m.row_number} &bull; {m.column_name}: {m.original_value} &rarr;{' '}
                        {m.cleaned_value}
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </>
          )}
        </div>
      )}

      {/* Section 4: Processing Efficiency */}
      {activeSection === 'efficiency' && (
        <div className="space-y-5">
          <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-4">
            {[
              { label: 'Total Processing Time', value: `${eff.total_processing_time_ms} ms` },
              {
                label: 'Peak Memory (Python Heap)',
                value: eff.peak_memory_mb != null ? `${eff.peak_memory_mb} MB` : 'Unavailable',
              },
              { label: 'Errors Detected', value: eff.errors_detected },
              {
                label: 'Corrections Applied',
                value: `${eff.corrections_applied} / ${eff.corrections_suggested}`,
              },
            ].map((c) => (
              <div key={c.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
                <p className="text-[11px] font-semibold text-ink-subtle">{c.label}</p>
                <p className="mt-1 font-mono text-2xl font-bold text-[#101828]">{c.value}</p>
              </div>
            ))}
          </div>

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
      {activeSection === 'ml' && (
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
          )}
        </div>
      )}
    </div>
  );
}
