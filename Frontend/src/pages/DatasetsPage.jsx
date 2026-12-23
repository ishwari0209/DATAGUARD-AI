import React, { useCallback, useEffect, useState } from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  ArrowUpDown,
  Calendar,
  Eye,
  FileSpreadsheet,
  Plus,
  Search,
  Trash2,
  UploadCloud,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import ConfirmModal from '../components/common/ConfirmModal';
import { PageTransition, TableSkeleton } from '../components/common/MotionPrimitives';
import { deleteDataset, listDatasets } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes, formatDateTime, formatNumber } from '../utils/formatters';

export default function DatasetsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const toast = useToast();

  const [search, setSearch] = useState(searchParams.get('search') || '');
  const [dateFilter, setDateFilter] = useState('all');
  const [sortBy, setSortBy] = useState('created_at');
  const [sortOrder, setSortOrder] = useState('desc');

  const [datasets, setDatasets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const loadDatasets = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const data = await listDatasets({
        search,
        date_filter: dateFilter,
        sort_by: sortBy,
        sort_order: sortOrder,
      });
      setDatasets(data.datasets || []);
    } catch (err) {
      setError(extractApiError(err, 'Failed to fetch datasets.'));
    } finally {
      setLoading(false);
    }
  }, [search, dateFilter, sortBy, sortOrder]);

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
      await deleteDataset(deleteTarget.id);
      toast.success(`"${deleteTarget.filename}" has been deleted.`, 'Dataset deleted');
      setDatasets((prev) => prev.filter((item) => item.id !== deleteTarget.id));
      setDeleteTarget(null);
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
            <h1 className="text-2xl font-bold tracking-tight text-[#101828]">Datasets</h1>
            <p className="mt-1 text-sm text-ink-muted">
              Search, filter, inspect, and manage your uploaded datasets.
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

        {/* Search, Filter & Sort Toolbar */}
        <div className="flex flex-col gap-3 rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card md:flex-row md:items-center md:justify-between">
          <div className="relative flex-1 md:max-w-md">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
            <input
              type="text"
              value={search}
              onChange={(e) => handleSearchChange(e.target.value)}
              placeholder="Search by dataset name..."
              className="h-10 w-full rounded-xl border border-sky-200/90 bg-[#F5FAFF] pl-10 pr-3.5 text-sm text-[#101828] placeholder:text-ink-subtle focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
            />
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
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
                <option value="total_rows:desc">Most Rows</option>
              </select>
            </div>
          </div>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-xs text-rose-700">
            {error}
          </div>
        )}

        {/* Datasets Listing */}
        <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
          {loading ? (
            <TableSkeleton rows={5} columns={5} />
          ) : datasets.length === 0 ? (
            <div className="flex flex-col items-center justify-center px-4 py-16 text-center">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-sky-200 bg-[#EAF6FF] text-sky-600">
                <FileSpreadsheet className="h-6 w-6" />
              </div>
              <h3 className="mt-4 text-sm font-semibold text-[#101828]">
                {search || dateFilter !== 'all'
                  ? 'No matching datasets found'
                  : 'No datasets uploaded yet'}
              </h3>
              <p className="mt-1 max-w-sm text-xs text-ink-subtle">
                {search || dateFilter !== 'all'
                  ? 'Try clearing your search query or adjusting the upload date filter.'
                  : 'Upload a CSV or XLSX file to validate its schema and preview rows.'}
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
                    <th className="px-4 py-3.5 font-semibold">Type</th>
                    <th className="px-4 py-3.5 font-semibold">File Size</th>
                    <th className="px-4 py-3.5 font-semibold">Rows &times; Columns</th>
                    <th className="px-4 py-3.5 font-semibold">Status</th>
                    <th className="px-4 py-3.5 font-semibold">Upload Date</th>
                    <th className="px-6 py-3.5 text-right font-semibold">Actions</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {datasets.map((ds) => (
                    <tr key={ds.id} className="transition-colors hover:bg-[#F5FAFF]">
                      <td className="whitespace-nowrap px-6 py-3.5 font-medium text-[#101828]">
                        <Link
                          to={`/datasets/${ds.id}`}
                          className="inline-flex items-center gap-3 hover:text-sky-700"
                        >
                          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-[#EAF6FF] text-sky-600">
                            <FileSpreadsheet className="h-4 w-4" />
                          </div>
                          <span>{ds.filename}</span>
                        </Link>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5">
                        <span className="rounded-md border border-sky-100 bg-[#F4FAFF] px-2 py-0.5 font-mono text-[11px] uppercase text-sky-700">
                          {ds.file_type}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {formatBytes(ds.file_size)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 font-mono text-ink-muted">
                        {formatNumber(ds.total_rows)} &times; {formatNumber(ds.total_columns)}
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5">
                        <span className="inline-flex items-center rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium capitalize text-emerald-700">
                          {ds.upload_status}
                        </span>
                      </td>
                      <td className="whitespace-nowrap px-4 py-3.5 text-ink-muted">
                        {formatDateTime(ds.created_at)}
                      </td>
                      <td className="whitespace-nowrap px-6 py-3.5 text-right">
                        <div className="inline-flex items-center gap-2">
                          <Link
                            to={`/datasets/${ds.id}`}
                            className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1.5 font-semibold text-[#101828] transition-colors hover:bg-[#EAF6FF]"
                          >
                            <Eye className="h-3.5 w-3.5 text-sky-600" />
                            View
                          </Link>
                          <button
                            type="button"
                            onClick={() => setDeleteTarget(ds)}
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-200 bg-white px-2.5 py-1.5 font-semibold text-rose-600 transition-colors hover:bg-rose-50"
                            aria-label={`Delete ${ds.filename}`}
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                            Delete
                          </button>
                        </div>
                      </td>
                    </tr>
                  ))}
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
            ? `Are you sure you want to permanently delete "${deleteTarget.filename}"? Both the stored file and metadata will be removed.`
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
