import React, { useCallback, useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  ArrowUpDown,
  Calendar,
  Eye,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
  Layers,
  MessageSquare,
  Plus,
  Search,
  Trash2,
  UploadCloud,
  Volume2,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import ConfirmModal from '../components/common/ConfirmModal';
import { PageTransition, TableSkeleton } from '../components/common/MotionPrimitives';
import { deleteDataset, listUnifiedDatasets } from '../services/datasetService';
import { deleteAudioDataset } from '../services/audioDatasetService';
import { deleteConversationDataset } from '../services/conversationDatasetService';
import { deleteImageDataset } from '../services/imageDatasetService';
import { deleteTextDataset } from '../services/textDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes, formatDateTime, formatNumber } from '../utils/formatters';

export default function DatasetsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const toast = useToast();

  const [typeFilter, setTypeFilter] = useState('all');
  const [search, setSearch] = useState(searchParams.get('search') || '');
  const [dateFilter, setDateFilter] = useState('all');
  const [sortBy, setSortBy] = useState('created_at');
  const [sortOrder, setSortOrder] = useState('desc');

  const [datasets, setDatasets] = useState([]);
  const [stats, setStats] = useState({
    total_datasets: 0,
    tabular_count: 0,
    text_count: 0,
    image_count: 0,
    audio_count: 0,
    multimodal_count: 0,
    conversational_count: 0,
  });
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const loadDatasets = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await listUnifiedDatasets({
        type_filter: typeFilter,
        search,
        date_filter: dateFilter,
        sort_by: sortBy,
        sort_order: sortOrder,
      });
      setDatasets(data.datasets || []);
      if (data.stats) setStats(data.stats);
    } catch (err) {
      setError(extractApiError(err, 'Failed to fetch datasets.'));
    } finally {
      setLoading(false);
    }
  }, [typeFilter, search, dateFilter, sortBy, sortOrder]);

  useEffect(() => {
    const timer = setTimeout(() => {
      loadDatasets();
    }, 200);
    return () => clearTimeout(timer);
  }, [loadDatasets]);

  useEffect(() => {
    const urlSearch = searchParams.get('search') || '';
    if (urlSearch !== search) {
      setSearch(urlSearch);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams]);

  const handleSearchChange = (value) => {
    setSearch(value);
    if (value.trim()) {
      setSearchParams({ search: value.trim() });
    } else {
      setSearchParams({});
    }
  };

  const handleSortChange = (value) => {
    const [field, order] = value.split(':');
    setSortBy(field);
    setSortOrder(order);
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setDeleting(true);
    try {
      if (deleteTarget.dataset_type === 'text') {
        await deleteTextDataset(deleteTarget.id);
      } else if (deleteTarget.dataset_type === 'conversational') {
        await deleteConversationDataset(deleteTarget.id);
      } else if (
        deleteTarget.dataset_type === 'audio' ||
        deleteTarget.preview_path?.startsWith('/audio-datasets/')
      ) {
        await deleteAudioDataset(deleteTarget.id);
      } else if (deleteTarget.dataset_type === 'image' || deleteTarget.dataset_type === 'multimodal') {
        await deleteImageDataset(deleteTarget.id);
      } else {
        await deleteDataset(deleteTarget.id);
      }
      toast.success(`"${deleteTarget.filename}" has been deleted.`, 'Dataset deleted');
      setDatasets((prev) => prev.filter((item) => item.uid !== deleteTarget.uid));
      setDeleteTarget(null);
      loadDatasets();
    } catch (err) {
      toast.error(extractApiError(err, 'Unable to delete dataset.'));
    } finally {
      setDeleting(false);
    }
  };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <h1 className="text-2xl font-bold tracking-tight text-[#101828]">My Datasets</h1>
            <p className="mt-1 text-sm text-ink-muted">
              Unified workspace for all Tabular and Text datasets, type detection history, and quality summaries.
            </p>
          </div>
          <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.98 }}>
            <Link
              to="/datasets/upload"
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
            >
              <Plus className="h-4 w-4 text-brand-400" />
              Upload Dataset
            </Link>
          </motion.div>
        </div>

        {/* Search, Type Filter & Sort Toolbar */}
        <div className="flex flex-col gap-3 rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card lg:flex-row lg:items-center lg:justify-between">
          <div className="flex flex-wrap items-center gap-2">
            {[
              { id: 'all', label: `All Datasets (${stats.total_datasets})` },
              { id: 'tabular', label: `Tabular (${stats.tabular_count})` },
              { id: 'text', label: `Text (${stats.text_count})` },
              { id: 'image', label: `Image (${stats.image_count ?? 0})` },
              { id: 'audio', label: `Audio (${stats.audio_count ?? 0})` },
              { id: 'multimodal', label: `Multimodal (${stats.multimodal_count ?? 0})` },
              { id: 'conversational', label: `Conversational (${stats.conversational_count ?? 0})` },
            ].map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setTypeFilter(tab.id)}
                className={`rounded-xl px-3.5 py-2 text-xs font-semibold transition ${
                  typeFilter === tab.id
                    ? 'bg-[#101828] text-white shadow-sm'
                    : 'bg-[#F5FAFF] text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <div className="flex flex-1 flex-wrap items-center justify-end gap-2.5">
            <div className="relative min-w-[210px] flex-1 lg:max-w-xs">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
              <input
                type="text"
                value={search}
                onChange={(e) => handleSearchChange(e.target.value)}
                placeholder="Search by dataset name..."
                className="h-10 w-full rounded-xl border border-sky-200/90 bg-[#F5FAFF] pl-10 pr-3.5 text-sm text-[#101828] placeholder:text-ink-subtle focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
              />
            </div>

            <div className="inline-flex items-center gap-2 rounded-xl border border-sky-200/90 bg-[#F5FAFF] px-3.5 py-2 text-xs">
              <Calendar className="h-3.5 w-3.5 text-sky-600" />
              <select
                value={dateFilter}
                onChange={(e) => setDateFilter(e.target.value)}
                aria-label="Filter by upload date"
                className="bg-transparent font-semibold text-[#101828] focus:outline-none"
              >
                <option value="all">All Dates</option>
                <option value="today">Uploaded Today</option>
                <option value="7d">Last 7 Days</option>
                <option value="30d">Last 30 Days</option>
              </select>
            </div>

            <div className="inline-flex items-center gap-2 rounded-xl border border-sky-200/90 bg-[#F5FAFF] px-3.5 py-2 text-xs">
              <ArrowUpDown className="h-3.5 w-3.5 text-sky-600" />
              <select
                value={`${sortBy}:${sortOrder}`}
                onChange={(e) => handleSortChange(e.target.value)}
                aria-label="Sort datasets"
                className="bg-transparent font-semibold text-[#101828] focus:outline-none"
              >
                <option value="created_at:desc">Newest First</option>
                <option value="created_at:asc">Oldest First</option>
                <option value="filename:asc">Name (A–Z)</option>
                <option value="filename:desc">Name (Z–A)</option>
                <option value="file_size:desc">Largest File</option>
                <option value="record_count:desc">Most Records</option>
              </select>
            </div>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* Unified Datasets Table */}
        <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
          {loading ? (
            <TableSkeleton rows={5} columns={7} />
          ) : datasets.length === 0 ? (
            <div className="flex flex-col items-center justify-center px-4 py-16 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-sky-200 bg-[#EAF6FF] text-sky-600">
                <FileSpreadsheet className="h-6 w-6" />
              </div>
              <h3 className="mt-4 text-sm font-semibold text-[#101828]">
                {search || dateFilter !== 'all' || typeFilter !== 'all'
                  ? 'No matching datasets found'
                  : 'No datasets uploaded yet'}
              </h3>
              <p className="mt-1 max-w-sm text-xs text-ink-subtle">
                {search || dateFilter !== 'all' || typeFilter !== 'all'
                  ? 'Try adjusting your dataset type filter or search query.'
                  : 'Upload any CSV, XLSX, XLS, TXT, JSON, or JSONL dataset to automatically detect its type and inspect quality.'}
              </p>
              <Link
                to="/datasets/upload"
                className="mt-5 inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white hover:bg-[#1D2939]"
              >
                <UploadCloud className="h-4 w-4 text-brand-400" />
                Upload New Dataset
              </Link>
            </div>
          ) : (
            <div className="custom-scrollbar overflow-x-auto">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    <th className="px-6 py-3.5 font-semibold">Dataset Name</th>
                    <th className="px-4 py-3.5 font-semibold">Format</th>
                    <th className="px-4 py-3.5 font-semibold">Detected Type</th>
                    <th className="px-4 py-3.5 font-semibold">Size / Volume</th>
                    <th className="px-4 py-3.5 font-semibold">Analysis Status</th>
                    <th className="px-4 py-3.5 font-semibold">Latest Quality Summary</th>
                    <th className="px-4 py-3.5 font-semibold">Upload Date</th>
                    <th className="px-6 py-3.5 text-right font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {datasets.map((ds) => {
                    const isText = ds.dataset_type === 'text';
                    const isImage = ds.dataset_type === 'image';
                    const isAudio = ds.dataset_type === 'audio';
                    const isMultimodal = ds.dataset_type === 'multimodal';
                    const isConversational = ds.dataset_type === 'conversational';
                    const Icon = isConversational
                      ? MessageSquare
                      : isAudio
                      ? Volume2
                      : isImage
                      ? ImageIcon
                      : isMultimodal
                      ? Layers
                      : isText
                      ? FileText
                      : FileSpreadsheet;
                    const iconTone = isConversational
                      ? 'bg-cyan-50 text-cyan-700'
                      : isAudio
                      ? 'bg-amber-50 text-amber-600'
                      : isImage
                      ? 'bg-emerald-50 text-emerald-600'
                      : isMultimodal
                      ? 'bg-violet-50 text-violet-600'
                      : isText
                      ? 'bg-indigo-50 text-indigo-600'
                      : 'bg-[#EAF6FF] text-sky-600';
                    const badgeTone = isConversational
                      ? 'bg-cyan-50 text-cyan-800'
                      : isAudio
                      ? 'bg-amber-50 text-amber-800'
                      : isImage
                      ? 'bg-emerald-50 text-emerald-700'
                      : isMultimodal
                      ? 'bg-violet-50 text-violet-700'
                      : isText
                      ? 'bg-indigo-50 text-indigo-700'
                      : 'bg-sky-50 text-sky-700';
                    return (
                      <tr key={ds.uid} className="transition-colors hover:bg-[#F5FAFF]">
                        <td className="whitespace-nowrap px-6 py-3.5 font-medium text-[#101828]">
                          <Link
                            to={ds.preview_path}
                            className="inline-flex items-center gap-3 hover:text-sky-700"
                          >
                            <div
                              className={`flex h-8 w-8 items-center justify-center rounded-lg ${iconTone}`}
                            >
                              <Icon className="h-4 w-4" />
                            </div>
                            <span>{ds.filename}</span>
                          </Link>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5">
                          <span className="rounded-md border border-sky-100 bg-[#F4FAFF] px-2 py-0.5 font-mono text-[11px] uppercase text-sky-700">
                            {ds.file_type}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5">
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-semibold capitalize ${badgeTone}`}
                          >
                            {ds.dataset_type}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                          <div>{formatBytes(ds.file_size)}</div>
                          <div className="font-mono text-[11px] text-ink-subtle">
                            {formatNumber(ds.record_count)}{' '}
                            {isImage
                              ? 'images'
                              : isMultimodal
                              ? `records × ${ds.column_count} cols`
                              : isText
                              ? 'records'
                              : `rows × ${ds.column_count} cols`}
                          </div>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5">
                          <span
                            className={`inline-flex items-center rounded-full px-2.5 py-0.5 text-[11px] font-medium capitalize ${
                              ds.analysis_status === 'completed'
                                ? 'bg-emerald-50 text-emerald-700'
                                : ds.analysis_status === 'failed'
                                ? 'bg-rose-50 text-rose-700'
                                : ds.analysis_status === 'running' || ds.analysis_status === 'pending'
                                ? 'bg-amber-50 text-amber-700'
                                : 'bg-slate-100 text-slate-600'
                            }`}
                          >
                            {ds.analysis_status.replace(/_/g, ' ')}
                          </span>
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                          {ds.quality_summary?.label || '—'}
                        </td>
                        <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                          {formatDateTime(ds.created_at)}
                        </td>
                        <td className="whitespace-nowrap px-6 py-3.5 text-right">
                          <div className="inline-flex items-center gap-2">
                            <Link
                              to={ds.preview_path}
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 font-semibold text-[#101828] transition-colors hover:bg-[#EAF6FF]"
                            >
                              <Eye className="h-3.5 w-3.5 text-sky-600" />
                              Preview
                            </Link>
                            <Link
                              to={ds.analysis_path}
                              className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-[#F4FAFF] px-2.5 py-1.5 font-semibold text-sky-700 transition-colors hover:bg-[#EAF6FF]"
                            >
                              <Activity className="h-3.5 w-3.5" />
                              {ds.latest_run_id ? 'Results' : 'Analyze'}
                            </Link>
                            <button
                              type="button"
                              onClick={() => setDeleteTarget(ds)}
                              className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 font-semibold text-rose-600 transition-colors hover:bg-rose-50"
                              aria-label={`Delete ${ds.filename}`}
                            >
                              <Trash2 className="h-3.5 w-3.5" />
                            </button>
                          </div>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </PageTransition>

      <ConfirmModal
        isOpen={Boolean(deleteTarget)}
        title="Delete Dataset"
        description={
          deleteTarget
            ? `Are you sure you want to permanently delete "${deleteTarget.filename}" (${deleteTarget.dataset_type})? Both the original file and analysis history will be removed.`
            : ''
        }
        confirmLabel="Delete Dataset"
        loading={deleting}
        onConfirm={confirmDelete}
        onCancel={() => !deleting && setDeleteTarget(null)}
      />
    </DashboardLayout>
  );
}
