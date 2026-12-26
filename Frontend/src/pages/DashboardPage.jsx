import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  CheckCheck,
  Database,
  FileBarChart2,
  FileSpreadsheet,
  FolderOpen,
  Plus,
  UploadCloud,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import DashboardLayout from '../components/layout/DashboardLayout';
import {
  AnimatedCounter,
  PageTransition,
  StaggerContainer,
  StaggerItem,
  TableSkeleton,
} from '../components/common/MotionPrimitives';
import { useAuth } from '../context/AuthContext';
import { listUnifiedAnalyses, listUnifiedDatasets } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { formatBytes, formatDate, formatNumber } from '../utils/formatters';

const EMPTY_TREND_DATA = [
  { label: 'Mon', score: 0 },
  { label: 'Tue', score: 0 },
  { label: 'Wed', score: 0 },
  { label: 'Thu', score: 0 },
  { label: 'Fri', score: 0 },
];

export default function DashboardPage() {
  const { displayName } = useAuth();
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [datasets, setDatasets] = useState([]);
  const [analysisTrend, setAnalysisTrend] = useState([]);
  const [stats, setStats] = useState({
    total_datasets: 0,
    datasets_analyzed: 0,
    issues_detected: 0,
    corrections_approved: 0,
  });

  useEffect(() => {
    let active = true;
    async function loadOverview() {
      setLoading(true);
      setError('');
      try {
        const [data, runs] = await Promise.all([
          listUnifiedDatasets({ sort_by: 'created_at', sort_order: 'desc' }),
          listUnifiedAnalyses().catch(() => []),
        ]);
        if (!active) return;
        setDatasets(data.datasets || []);
        const completedRuns = (runs || [])
          .filter((r) => r.status === 'completed' && r.overall_score !== null)
          .slice(0, 10)
          .reverse()
          .map((r) => ({
            label:
              r.dataset_filename.length > 12
                ? `${r.dataset_filename.slice(0, 10)}…`
                : r.dataset_filename,
            score: r.overall_score,
          }));
        setAnalysisTrend(completedRuns);
        setStats(
          data.stats || {
            total_datasets: 0,
            datasets_analyzed: 0,
            issues_detected: 0,
            corrections_approved: 0,
          }
        );
      } catch (err) {
        if (!active) return;
        setError(extractApiError(err, 'Unable to load dashboard overview.'));
      } finally {
        if (active) setLoading(false);
      }
    }
    loadOverview();
    return () => {
      active = false;
    };
  }, []);

  const statCards = [
    {
      label: 'Total Datasets',
      value: stats.total_datasets,
      icon: Database,
      hint: 'Uploaded & validated',
      iconStyle: 'bg-[#EAF6FF] text-sky-600 ring-1 ring-sky-200/80',
    },
    {
      label: 'Datasets Analyzed',
      value: stats.datasets_analyzed,
      icon: Activity,
      hint: 'LangGraph multi-agent runs',
      iconStyle: 'bg-[#EAF6FF] text-sky-600 ring-1 ring-sky-200/80',
    },
    {
      label: 'Issues Detected',
      value: stats.issues_detected,
      icon: AlertTriangle,
      hint: 'Across analyzed datasets',
      iconStyle: 'bg-amber-50 text-amber-600 ring-1 ring-amber-200/80',
    },
    {
      label: 'Corrections Approved',
      value: stats.corrections_approved,
      icon: CheckCheck,
      hint: 'Reviewed & approved fixes',
      iconStyle: 'bg-emerald-50 text-emerald-600 ring-1 ring-emerald-200/80',
    },
  ];

  const recentDatasets = datasets.slice(0, 5);

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        {/* Welcome Header Card */}
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
              <span className="h-1.5 w-1.5 rounded-full bg-brand-400" />
              Enterprise Workspace
            </span>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828] sm:text-[26px]">
              Welcome back, {displayName}
            </h1>
            <p className="mt-1 text-sm text-ink-muted">
              Monitor and improve your dataset quality.
            </p>
          </div>
          <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.98 }}>
            <Link
              to="/datasets/upload"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#101828] px-5 py-3 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
            >
              <Plus className="h-4 w-4 text-brand-400" />
              Upload New Dataset
            </Link>
          </motion.div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* Statistics Cards */}
        <StaggerContainer className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
          {statCards.map((card) => {
            const Icon = card.icon;
            return (
              <StaggerItem key={card.label}>
                <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card transition-all hover:-translate-y-0.5 hover:border-sky-300 hover:shadow-elevated">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-ink-muted">
                      {card.label}
                    </span>
                    <div
                      className={`flex h-9 w-9 items-center justify-center rounded-xl ${card.iconStyle}`}
                    >
                      <Icon className="h-4 w-4" />
                    </div>
                  </div>
                  <div className="mt-3 text-3xl font-bold tracking-tight text-[#101828]">
                    {loading ? (
                      <div className="h-9 w-16 animate-pulse rounded-lg bg-[#EAF6FF]" />
                    ) : (
                      <AnimatedCounter value={card.value} />
                    )}
                  </div>
                  <p className="mt-1.5 text-[11px] font-medium text-ink-subtle">
                    {card.hint}
                  </p>
                </div>
              </StaggerItem>
            );
          })}
        </StaggerContainer>

        {/* Quick Actions + Chart Grid */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Data Quality Trends Chart Card */}
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-8">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-base font-semibold text-[#101828]">
                  Data Quality Trends
                </h2>
                <p className="mt-0.5 text-xs text-ink-subtle">
                  Historical quality scores across automated analysis runs
                </p>
              </div>
              <span className="rounded-full border border-sky-200 bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
                {analysisTrend.length > 0 ? `${analysisTrend.length} Run(s)` : 'Awaiting Analysis'}
              </span>
            </div>

            <div className="relative mt-5 h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <AreaChart
                  data={analysisTrend.length > 0 ? analysisTrend : EMPTY_TREND_DATA}
                  margin={{ top: 10, right: 10, left: -24, bottom: 0 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="#E0F2FE" />
                  <XAxis
                    dataKey="label"
                    tick={{ fontSize: 11, fill: '#667085' }}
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
                    formatter={(v) => [`${v} / 100`, 'Quality Score']}
                    contentStyle={{ borderRadius: 12, borderColor: '#BAE6FD', fontSize: 12 }}
                  />
                  <Area
                    type="monotone"
                    dataKey="score"
                    stroke={analysisTrend.length > 0 ? '#0EA5E9' : '#7DD3FC'}
                    fill="#EAF6FF"
                    strokeWidth={2.5}
                  />
                </AreaChart>
              </ResponsiveContainer>

              {/* Empty State Overlay only when no analyses have completed */}
              {analysisTrend.length === 0 && (
                <div className="absolute inset-0 flex flex-col items-center justify-center rounded-xl bg-white/80 px-4 text-center backdrop-blur-[1px]">
                  <div className="flex h-11 w-11 items-center justify-center rounded-2xl border border-sky-200 bg-[#EAF6FF] text-sky-600 shadow-sm">
                    <Activity className="h-5 w-5" />
                  </div>
                  <p className="mt-3 text-sm font-semibold text-[#101828]">
                    No quality trend data yet
                  </p>
                  <p className="mt-1 max-w-md text-xs leading-relaxed text-ink-subtle">
                    Open any uploaded dataset and click Analyze Dataset to generate
                    real quality scores and multi-agent reports.
                  </p>
                </div>
              )}
            </div>
          </div>

          {/* Quick Actions Card */}
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-4">
            <h2 className="text-base font-semibold text-[#101828]">Quick Actions</h2>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Common dataset management workflows
            </p>

            <div className="mt-5 space-y-3">
              <Link
                to="/datasets/upload"
                className="group flex items-center justify-between rounded-xl border border-sky-200 bg-[#F4FAFF] p-4 transition-all hover:border-brand-400 hover:bg-[#EAF6FF]"
              >
                <div className="flex items-center gap-3.5">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#101828] text-white shadow-sm">
                    <UploadCloud className="h-4 w-4 text-brand-400" />
                  </div>
                  <div>
                    <p className="text-xs font-semibold text-[#101828]">
                      Upload New Dataset
                    </p>
                    <p className="text-[11px] text-ink-subtle">
                      Validate CSV or XLSX files
                    </p>
                  </div>
                </div>
                <ArrowRight className="h-4 w-4 text-sky-600 transition-transform group-hover:translate-x-0.5" />
              </Link>

              <Link
                to="/datasets"
                className="group flex items-center justify-between rounded-xl border border-sky-200/80 bg-white p-4 transition-all hover:border-sky-300 hover:bg-[#F5FAFF]"
              >
                <div className="flex items-center gap-3.5">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-600">
                    <FolderOpen className="h-4 w-4" />
                  </div>
                  <div>
                    <p className="text-xs font-semibold text-[#101828]">View Datasets</p>
                    <p className="text-[11px] text-ink-subtle">
                      Inspect schemas &amp; previews
                    </p>
                  </div>
                </div>
                <ArrowRight className="h-4 w-4 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:text-[#101828]" />
              </Link>

              <Link
                to="/reports"
                className="group flex items-center justify-between rounded-xl border border-sky-200/80 bg-white p-4 transition-all hover:border-sky-300 hover:bg-[#F5FAFF]"
              >
                <div className="flex items-center gap-3.5">
                  <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-600">
                    <FileBarChart2 className="h-4 w-4" />
                  </div>
                  <div>
                    <p className="text-xs font-semibold text-[#101828]">View Reports</p>
                    <p className="text-[11px] text-ink-subtle">
                      Audit &amp; quality summaries
                    </p>
                  </div>
                </div>
                <ArrowRight className="h-4 w-4 text-slate-400 transition-transform group-hover:translate-x-0.5 group-hover:text-[#101828]" />
              </Link>
            </div>
          </div>
        </div>

        {/* Recent Uploaded Datasets */}
        <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
          <div className="flex items-center justify-between border-b border-sky-100 bg-[#F8FCFF] px-6 py-4">
            <div>
              <h2 className="text-base font-semibold text-[#101828]">
                Recent Uploaded Datasets
              </h2>
              <p className="mt-0.5 text-xs text-ink-subtle">
                Latest validated CSV and Excel files in your workspace
              </p>
            </div>
            <Link
              to="/datasets"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
            >
              View all
              <ArrowRight className="h-3.5 w-3.5" />
            </Link>
          </div>

          {loading ? (
            <TableSkeleton rows={4} columns={5} />
          ) : recentDatasets.length === 0 ? (
            <div className="flex flex-col items-center justify-center px-4 py-14 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-sky-200 bg-[#EAF6FF] text-sky-600">
                <FileSpreadsheet className="h-5 w-5" />
              </div>
              <p className="mt-3.5 text-sm font-semibold text-[#101828]">
                No datasets uploaded yet
              </p>
              <p className="mt-1 max-w-sm text-xs text-ink-subtle">
                Upload your first CSV or XLSX dataset to validate headers, detect
                column types, and preview sample rows.
              </p>
              <Link
                to="/datasets/upload"
                className="mt-5 inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#1D2939]"
              >
                <UploadCloud className="h-3.5 w-3.5 text-brand-400" />
                Upload Dataset
              </Link>
            </div>
          ) : (
            <div className="custom-scrollbar overflow-x-auto">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    <th className="px-6 py-3.5 font-semibold">Dataset Name</th>
                    <th className="px-4 py-3.5 font-semibold">Upload Date</th>
                    <th className="px-4 py-3.5 font-semibold">File Size</th>
                    <th className="px-4 py-3.5 font-semibold">Rows</th>
                    <th className="px-4 py-3.5 font-semibold">Columns</th>
                    <th className="px-4 py-3.5 font-semibold">Status</th>
                    <th className="px-6 py-3.5 text-right font-semibold">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {recentDatasets.map((ds) => (
                    <tr key={ds.uid || ds.id} className="transition-colors hover:bg-[#F5FAFF]">
                      <td className="whitespace-nowrap px-6 py-3.5 font-medium text-[#101828]">
                        <Link
                          to={ds.preview_path || `/datasets/${ds.id}`}
                          className="inline-flex items-center gap-2.5 hover:text-sky-700"
                        >
                          <FileSpreadsheet className="h-4 w-4 text-sky-500" />
                          <span>{ds.filename}</span>
                          {ds.dataset_type && (
                            <span
                              className={`rounded px-1.5 py-0.5 text-[10px] font-semibold uppercase ${
                                ds.dataset_type === 'audio'
                                  ? 'bg-amber-50 text-amber-800'
                                  : ds.dataset_type === 'image'
                                  ? 'bg-emerald-50 text-emerald-700'
                                  : ds.dataset_type === 'multimodal'
                                  ? 'bg-violet-50 text-violet-700'
                                  : ds.dataset_type === 'text'
                                  ? 'bg-indigo-50 text-indigo-700'
                                  : 'bg-[#EAF6FF] text-sky-700'
                              }`}
                            >
                              {ds.dataset_type}
                            </span>
                          )}
                        </Link>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {formatDate(ds.created_at)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {formatBytes(ds.file_size)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-mono text-ink-muted">
                        {formatNumber(ds.record_count ?? ds.total_rows)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-mono text-ink-muted">
                        {formatNumber(ds.column_count ?? ds.total_columns)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5">
                        <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium capitalize text-emerald-700">
                          {(ds.analysis_status || ds.upload_status || 'validated').replace(/_/g, ' ')}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-6 py-3.5 text-right">
                        <Link
                          to={ds.preview_path || `/datasets/${ds.id}`}
                          className="font-semibold text-sky-700 hover:text-sky-800"
                        >
                          Preview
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
