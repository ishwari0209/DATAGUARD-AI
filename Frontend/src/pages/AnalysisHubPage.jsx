import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import {
  Activity,
  ArrowRight,
  Bot,
  CheckCheck,
  CopyCheck,
  FileBarChart2,
  FileSpreadsheet,
  Play,
  SearchCheck,
  ShieldAlert,
  ShieldCheck,
  Wand2,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition, TableSkeleton } from '../components/common/MotionPrimitives';
import { listAllAnalyses } from '../services/analysisService';
import { listDatasets } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { formatDateTime } from '../utils/formatters';

const AGENT_DIRECTORY = [
  {
    name: 'Missing Value Detection Agent',
    role: 'Scans null, NaN, and empty string rates per column with severity & imputation advice.',
    icon: SearchCheck,
    tech: 'Pandas Vectorized Inspection',
  },
  {
    name: 'Duplicate Detection Agent',
    role: 'Identifies full-row duplicates and potential key-column collisions with row numbers.',
    icon: CopyCheck,
    tech: 'Subset & Full-Row Deduplication',
  },
  {
    name: 'Anomaly Detection Agent',
    role: 'Detects suspicious numerical outliers with median imputation & scaling preprocessing.',
    icon: ShieldAlert,
    tech: 'Scikit-learn Isolation Forest',
  },
  {
    name: 'Data Correction Agent',
    role: 'Generates explainable imputation, text standardization & ISO date normalization fixes.',
    icon: Wand2,
    tech: 'Rule Engine + Gemini API',
  },
  {
    name: 'Supervisor Verification Agent',
    role: 'Orchestrates all specialized agents, computes 0–100 Quality Score & unifies reporting.',
    icon: ShieldCheck,
    tech: 'LangGraph StateGraph',
  },
];

export default function AnalysisHubPage({ mode = 'analysis' }) {
  const [runs, setRuns] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  useEffect(() => {
    let active = true;
    async function load() {
      setLoading(true);
      setError('');
      try {
        const [runsData, dsData] = await Promise.all([
          listAllAnalyses(),
          listDatasets({ sort_by: 'created_at', sort_order: 'desc' }),
        ]);
        if (!active) return;
        setRuns(runsData || []);
        setDatasets(dsData.datasets || []);
      } catch (err) {
        if (active) setError(extractApiError(err, 'Failed to load analysis workspace.'));
      } finally {
        if (active) setLoading(false);
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  const meta = {
    analysis: {
      title: 'Multi-Agent Data Analysis',
      subtitle: 'Launch automated LangGraph quality analysis or inspect completed runs.',
      icon: Activity,
    },
    agents: {
      title: 'Specialized AI Agents',
      subtitle: 'LangGraph-orchestrated agents working collaboratively on your datasets.',
      icon: Bot,
    },
    corrections: {
      title: 'Corrections Review Queue',
      subtitle: 'Review AI-recommended repairs and apply approved fixes to cleaned exports.',
      icon: CheckCheck,
    },
    reports: {
      title: 'Data Quality Reports',
      subtitle: 'Historical quality scores across Completeness, Uniqueness, Validity, and Consistency.',
      icon: FileBarChart2,
    },
  }[mode] || {
    title: 'Multi-Agent Data Analysis',
    subtitle: 'Launch automated LangGraph quality analysis or inspect completed runs.',
    icon: Activity,
  };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-[#101828]">
              {meta.title}
            </h1>
            <p className="mt-1 text-sm text-ink-muted">{meta.subtitle}</p>
          </div>
          <Link
            to="/datasets"
            className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#1D2939]"
          >
            Select Dataset to Analyze
            <ArrowRight className="h-3.5 w-3.5 text-brand-400" />
          </Link>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* Agent Architecture Grid on /agents */}
        {mode === 'agents' && (
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2 lg:grid-cols-3">
            {AGENT_DIRECTORY.map((agent) => {
              const Icon = agent.icon;
              return (
                <div
                  key={agent.name}
                  className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card"
                >
                  <div className="flex items-center justify-between">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-600">
                      <Icon className="h-5 w-5" />
                    </div>
                    <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                      Active
                    </span>
                  </div>
                  <h2 className="mt-4 text-sm font-bold text-[#101828]">{agent.name}</h2>
                  <p className="mt-1.5 text-xs leading-relaxed text-ink-muted">{agent.role}</p>
                  <p className="mt-3 inline-block rounded-md bg-[#F4FAFF] px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-700">
                    {agent.tech}
                  </p>
                </div>
              );
            })}
          </div>
        )}

        {/* Quick Launch Analysis on Uploaded Datasets */}
        {mode === 'analysis' && datasets.length > 0 && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
            <h2 className="text-sm font-bold text-[#101828]">
              Run Analysis on an Uploaded Dataset
            </h2>
            <div className="mt-4 grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
              {datasets.slice(0, 6).map((ds) => (
                <div
                  key={ds.id}
                  className="flex items-center justify-between rounded-xl border border-sky-200/80 bg-[#F7FBFF] p-3.5"
                >
                  <div className="min-w-0 pr-3">
                    <p className="truncate text-xs font-semibold text-[#101828]">
                      {ds.filename}
                    </p>
                    <p className="text-[11px] text-ink-subtle">
                      {ds.total_rows} rows &times; {ds.total_columns} cols
                    </p>
                  </div>
                  <Link
                    to={`/datasets/${ds.id}/analysis?start=1`}
                    className="inline-flex shrink-0 items-center gap-1 rounded-lg bg-[#101828] px-3 py-1.5 text-[11px] font-semibold text-white hover:bg-[#1D2939]"
                  >
                    <Play className="h-3 w-3 text-brand-400" />
                    Analyze
                  </Link>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Analysis History & Quality Reports Table */}
        <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
          <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-4">
            <h2 className="text-sm font-bold text-[#101828]">
              {mode === 'corrections'
                ? 'Datasets with Correction Suggestions'
                : 'Completed & Recent Analysis Runs'}
            </h2>
          </div>

          {loading ? (
            <TableSkeleton rows={4} columns={5} />
          ) : runs.length === 0 ? (
            <div className="px-6 py-14 text-center">
              <FileSpreadsheet className="mx-auto h-8 w-8 text-sky-500" />
              <p className="mt-3 text-sm font-semibold text-[#101828]">
                No dataset analyses run yet
              </p>
              <p className="mt-1 text-xs text-ink-subtle">
                Open any uploaded dataset and click Analyze Dataset to run the multi-agent pipeline.
              </p>
              <Link
                to="/datasets"
                className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white"
              >
                Go to Datasets
              </Link>
            </div>
          ) : (
            <div className="custom-scrollbar overflow-x-auto">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    <th className="px-6 py-3.5 font-semibold">Dataset</th>
                    <th className="px-4 py-3.5 font-semibold">Status</th>
                    <th className="px-4 py-3.5 font-semibold">Quality Score</th>
                    <th className="px-4 py-3.5 font-semibold">Issues / Rows</th>
                    <th className="px-4 py-3.5 font-semibold">Corrections</th>
                    <th className="px-4 py-3.5 font-semibold">Analyzed At</th>
                    <th className="px-6 py-3.5 text-right font-semibold">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {runs.map((r) => (
                    <tr key={r.run_id} className="hover:bg-[#F5FAFF]">
                      <td className="whitespace-nowrap px-6 py-3.5 font-semibold text-[#101828]">
                        <div>
                          <span>{r.dataset_filename}</span>
                          {r.dataset_version && (
                            <span className="ml-2 rounded bg-[#EAF6FF] px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-700">
                              {r.dataset_version}
                            </span>
                          )}
                        </div>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5">
                        <span
                          className={`inline-flex rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${
                            r.status === 'completed'
                              ? 'bg-emerald-50 text-emerald-700'
                              : r.status === 'failed'
                              ? 'bg-rose-50 text-rose-700'
                              : 'bg-[#EAF6FF] text-sky-700'
                          }`}
                        >
                          {r.status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-bold text-[#101828]">
                        {r.overall_score !== null ? `${r.overall_score} / 100` : '—'}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-mono text-ink-muted">
                        {r.total_issues} issues &bull; {r.affected_rows} rows
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {r.pending_suggestions} pending / {r.approved_suggestions} approved
                        {r.applied_suggestions > 0 ? ` / ${r.applied_suggestions} applied` : ''}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {formatDateTime(r.completed_at || r.created_at)}
                      </td>
                      <td className="whitespace-nowrap px-6 py-3.5 text-right">
                        <Link
                          to={`/analysis/${r.run_id}`}
                          className="inline-flex items-center gap-1 font-semibold text-sky-700 hover:text-sky-800"
                        >
                          Open Report
                          <ArrowRight className="h-3.5 w-3.5" />
                        </Link>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </PageTransition>
    </DashboardLayout>
  );
}
