import React, { useMemo, useState } from 'react';
import {
  Bot,
  CheckCircle2,
  CopyCheck,
  SearchCheck,
  ShieldAlert,
  ShieldCheck,
  Wand2,
} from 'lucide-react';

const SEVERITY_BADGE = {
  Critical: 'bg-rose-50 text-rose-700 ring-rose-200',
  High: 'bg-orange-50 text-orange-700 ring-orange-200',
  Medium: 'bg-amber-50 text-amber-700 ring-amber-200',
  Low: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
};

const AGENT_LABELS = {
  missing_value: 'Missing Value Agent',
  duplicate: 'Duplicate Agent',
  anomaly: 'Anomaly Agent (Isolation Forest)',
  data_correction: 'Data Correction Agent',
  supervisor: 'Supervisor Agent',
};

export default function FindingsAndColumnsSection({
  agentStates = {},
  columnQuality = [],
  findings = [],
}) {
  const [agentFilter, setAgentFilter] = useState('all');
  const [severityFilter, setSeverityFilter] = useState('all');

  const agentCards = [
    { key: 'missing_value', label: 'Missing Value Agent', icon: SearchCheck },
    { key: 'duplicate', label: 'Duplicate Agent', icon: CopyCheck },
    { key: 'anomaly', label: 'Anomaly Agent', icon: ShieldAlert },
    { key: 'data_correction', label: 'Correction Agent', icon: Wand2 },
    { key: 'supervisor', label: 'Supervisor (LangGraph)', icon: ShieldCheck },
  ];

  const filteredFindings = useMemo(() => {
    return findings.filter((item) => {
      if (agentFilter !== 'all' && item.agent_name !== agentFilter) return false;
      if (severityFilter !== 'all' && item.severity !== severityFilter) return false;
      return true;
    });
  }, [findings, agentFilter, severityFilter]);

  return (
    <div className="space-y-6">
      {/* Agent Status Cards */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
        {agentCards.map((card) => {
          const Icon = card.icon;
          const st = agentStates?.[card.key] || {};
          return (
            <div
              key={card.key}
              className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
            >
              <div className="flex items-center justify-between gap-2">
                <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#EAF6FF] text-sky-600">
                  <Icon className="h-4 w-4" />
                </div>
                <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[10px] font-semibold capitalize text-emerald-700">
                  <CheckCircle2 className="h-3 w-3" />
                  {st.status || 'completed'}
                </span>
              </div>
              <p className="mt-3 text-xs font-bold text-[#101828]">{card.label}</p>
              <p className="mt-1 line-clamp-3 text-[11px] leading-relaxed text-ink-muted">
                {st.summary || st.message || 'Analysis completed.'}
              </p>
            </div>
          );
        })}
      </div>

      {/* Column-Wise Quality Analysis Table */}
      <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
        <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-4">
          <h3 className="text-sm font-semibold text-[#101828]">
            Column-Wise Quality Analysis
          </h3>
          <p className="mt-0.5 text-xs text-ink-subtle">
            Missing values, Isolation Forest anomalies, and format consistency per column
          </p>
        </div>
        <div className="custom-scrollbar overflow-x-auto">
          <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
            <thead className="bg-[#F5FAFF] text-ink-subtle">
              <tr>
                <th className="px-6 py-3 font-semibold">Column Name</th>
                <th className="px-4 py-3 font-semibold">Pandas Type</th>
                <th className="px-4 py-3 font-semibold">Missing Cells</th>
                <th className="px-4 py-3 font-semibold">Missing %</th>
                <th className="px-4 py-3 font-semibold">Anomalies</th>
                <th className="px-4 py-3 font-semibold">Format Issues</th>
                <th className="px-4 py-3 font-semibold">Column Score</th>
                <th className="px-6 py-3 font-semibold">Status</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {columnQuality.map((col) => (
                <tr key={col.column} className="hover:bg-[#F5FAFF]">
                  <td className="whitespace-nowrap px-6 py-3 font-mono font-semibold text-[#101828]">
                    {col.column}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-ink-subtle">
                    {col.dtype}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-ink-muted">
                    {col.missing_count}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-ink-muted">
                    {col.missing_percentage}%
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-ink-muted">
                    {col.anomaly_count}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-mono text-ink-muted">
                    {col.format_issues}
                  </td>
                  <td className="whitespace-nowrap px-4 py-3 font-bold text-[#101828]">
                    {col.quality_score}%
                  </td>
                  <td className="whitespace-nowrap px-6 py-3">
                    <span
                      className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ${
                        col.status === 'Healthy'
                          ? 'bg-emerald-50 text-emerald-700'
                          : col.status === 'Needs Review'
                          ? 'bg-amber-50 text-amber-700'
                          : 'bg-rose-50 text-rose-700'
                      }`}
                    >
                      {col.status}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Detailed Agent Findings Table */}
      <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
        <div className="flex flex-col justify-between gap-3 border-b border-sky-100 bg-[#F8FCFF] px-6 py-4 sm:flex-row sm:items-center">
          <div>
            <h3 className="text-sm font-semibold text-[#101828]">
              Detailed Agent Findings ({filteredFindings.length})
            </h3>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Inspect exact columns, row numbers, observed values, and recommendations
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            <select
              value={agentFilter}
              onChange={(e) => setAgentFilter(e.target.value)}
              aria-label="Filter findings by agent"
              className="rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] focus:outline-none"
            >
              <option value="all">All Agents</option>
              <option value="missing_value">Missing Value Agent</option>
              <option value="duplicate">Duplicate Agent</option>
              <option value="anomaly">Anomaly Agent</option>
              <option value="data_correction">Format &amp; Validity Checks</option>
            </select>

            <select
              value={severityFilter}
              onChange={(e) => setSeverityFilter(e.target.value)}
              aria-label="Filter findings by severity"
              className="rounded-xl border border-sky-200 bg-white px-3 py-1.5 text-xs font-semibold text-[#101828] focus:outline-none"
            >
              <option value="all">All Severities</option>
              <option value="Critical">Critical</option>
              <option value="High">High</option>
              <option value="Medium">Medium</option>
              <option value="Low">Low</option>
            </select>
          </div>
        </div>

        {filteredFindings.length === 0 ? (
          <div className="flex flex-col items-center justify-center px-4 py-12 text-center">
            <Bot className="h-8 w-8 text-sky-500" />
            <p className="mt-2.5 text-sm font-semibold text-[#101828]">
              No findings match this filter
            </p>
            <p className="mt-1 text-xs text-ink-subtle">
              Adjust the agent or severity filter above to view all observations.
            </p>
          </div>
        ) : (
          <div className="custom-scrollbar overflow-x-auto">
            <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
              <thead className="bg-[#F5FAFF] text-ink-subtle">
                <tr>
                  <th className="px-6 py-3 font-semibold">Severity</th>
                  <th className="px-4 py-3 font-semibold">Agent</th>
                  <th className="px-4 py-3 font-semibold">Column / Scope</th>
                  <th className="px-4 py-3 font-semibold">Row #</th>
                  <th className="px-4 py-3 font-semibold">Observed / Details</th>
                  <th className="px-6 py-3 font-semibold">Recommendation</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {filteredFindings.map((f) => (
                  <tr key={f.id} className="align-top hover:bg-[#F5FAFF]">
                    <td className="whitespace-nowrap px-6 py-3.5">
                      <span
                        className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold ring-1 ring-inset ${
                          SEVERITY_BADGE[f.severity] || SEVERITY_BADGE.Low
                        }`}
                      >
                        {f.severity}
                      </span>
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 font-medium text-[#101828]">
                      {AGENT_LABELS[f.agent_name] || f.agent_name}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 font-mono text-sky-700">
                      {f.column_name || 'All Columns'}
                    </td>
                    <td className="whitespace-nowrap px-4 py-3.5 font-mono text-ink-muted">
                      {f.row_number ? `Row ${f.row_number}` : `${f.affected_count} rows`}
                    </td>
                    <td className="max-w-sm px-4 py-3.5 text-ink-muted">
                      <p className="font-semibold text-[#101828]">{f.title}</p>
                      <p className="mt-0.5 leading-relaxed">{f.description}</p>
                    </td>
                    <td className="max-w-sm px-6 py-3.5 text-ink-muted leading-relaxed">
                      {f.recommendation}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
