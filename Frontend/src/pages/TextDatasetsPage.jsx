import { useEffect, useMemo, useState } from 'react';
import { Link, useNavigate } from 'react-router-dom';
import {
  FileText,
  Upload,
  Search,
  Trash2,
  Eye,
  BarChart3,
  AlertTriangle,
  Loader2,
  CheckCircle2,
  Clock,
} from 'lucide-react';
import { deleteTextDataset, listTextDatasets } from '../services/textDatasetService';
import { extractApiError } from '../services/api';

function formatBytes(bytes) {
  if (!bytes) return '0 B';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export default function TextDatasetsPage() {
  const navigate = useNavigate();
  const [datasets, setDatasets] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [search, setSearch] = useState('');
  const [formatFilter, setFormatFilter] = useState('all');
  const [deleteTarget, setDeleteTarget] = useState(null);
  const [deleting, setDeleting] = useState(false);

  const fetchDatasets = async () => {
    try {
      setLoading(true);
      setError('');
      const res = await listTextDatasets();
      setDatasets(res.datasets || []);
    } catch (err) {
      setError(extractApiError(err, 'Failed to load text datasets.'));
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    fetchDatasets();
  }, []);

  const filtered = useMemo(() => {
    return datasets.filter((ds) => {
      const matchesFormat = formatFilter === 'all' || ds.file_type === formatFilter;
      const matchesSearch =
        !search.trim() ||
        ds.filename.toLowerCase().includes(search.trim().toLowerCase()) ||
        (ds.selected_text_column || '').toLowerCase().includes(search.trim().toLowerCase());
      return matchesFormat && matchesSearch;
    });
  }, [datasets, formatFilter, search]);

  const handleConfirmDelete = async () => {
    if (!deleteTarget) return;
    try {
      setDeleting(true);
      await deleteTextDataset(deleteTarget.id);
      setDatasets((prev) => prev.filter((item) => item.id !== deleteTarget.id));
      setDeleteTarget(null);
    } catch (err) {
      setError(extractApiError(err, 'Failed to delete text dataset.'));
    } finally {
      setDeleting(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-100 flex items-center gap-2.5">
            <FileText className="w-6 h-6 text-indigo-400" />
            Text Datasets
          </h1>
          <p className="text-sm text-slate-400 mt-1">
            Upload, preprocess, and run Phase 1 multi-agent quality detection on TXT, CSV, JSON, and JSONL corpora.
          </p>
        </div>
        <Link
          to="/text-datasets/upload"
          className="inline-flex items-center justify-center gap-2 px-4 py-2.5 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium transition shadow-lg shadow-indigo-600/20"
        >
          <Upload className="w-4 h-4" />
          Upload Text Dataset
        </Link>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-300 flex items-center gap-2.5">
          <AlertTriangle className="w-4 h-4 shrink-0" />
          <span>{error}</span>
        </div>
      )}

      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 flex flex-col sm:flex-row gap-3 items-stretch sm:items-center justify-between">
        <div className="relative flex-1 max-w-md">
          <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Search by filename or text column..."
            className="w-full pl-9 pr-3 py-2 rounded-xl bg-slate-950/70 border border-slate-800 text-sm text-slate-100 placeholder-slate-500 focus:outline-none focus:border-indigo-500"
          />
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          {['all', 'txt', 'csv', 'json', 'jsonl'].map((fmt) => (
            <button
              key={fmt}
              type="button"
              onClick={() => setFormatFilter(fmt)}
              className={`px-3 py-1.5 rounded-lg text-xs font-medium uppercase transition ${
                formatFilter === fmt
                  ? 'bg-indigo-600 text-white'
                  : 'bg-slate-800/70 text-slate-300 hover:bg-slate-800'
              }`}
            >
              {fmt}
            </button>
          ))}
        </div>
      </div>

      {loading ? (
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-12 flex items-center justify-center gap-3 text-slate-400">
          <Loader2 className="w-5 h-5 animate-spin text-indigo-400" />
          <span>Loading text datasets...</span>
        </div>
      ) : filtered.length === 0 ? (
        <div className="rounded-2xl border border-dashed border-slate-700 bg-slate-900/40 p-12 text-center space-y-3">
          <FileText className="w-10 h-10 text-slate-500 mx-auto" />
          <h3 className="text-base font-semibold text-slate-200">
            {datasets.length === 0 ? 'No text datasets uploaded yet' : 'No matching text datasets'}
          </h3>
          <p className="text-sm text-slate-400 max-w-md mx-auto">
            Upload a TXT, CSV, JSON, or JSONL dataset to preview text statistics and inspect missing, duplicate, noise, spelling, and structure issues.
          </p>
          <div className="pt-2">
            <Link
              to="/text-datasets/upload"
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-indigo-600 hover:bg-indigo-500 text-white text-sm font-medium transition"
            >
              <Upload className="w-4 h-4" />
              Upload First Text Dataset
            </Link>
          </div>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-4">
          {filtered.map((ds) => (
            <div
              key={ds.id}
              className="rounded-2xl border border-slate-800 bg-slate-900/70 p-5 flex flex-col lg:flex-row lg:items-center justify-between gap-4 hover:border-slate-700 transition"
            >
              <div className="space-y-2 min-w-0">
                <div className="flex items-center gap-2.5 flex-wrap">
                  <span className="px-2.5 py-0.5 rounded-md bg-indigo-500/15 border border-indigo-500/30 text-indigo-300 text-xs font-semibold uppercase">
                    {ds.file_type}
                  </span>
                  <h3 className="text-base font-semibold text-slate-100 truncate">
                    {ds.filename}
                  </h3>
                  {ds.latest_run_status === 'completed' && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 text-xs">
                      <CheckCircle2 className="w-3.5 h-3.5" />
                      Analyzed
                    </span>
                  )}
                  {(ds.latest_run_status === 'running' || ds.latest_run_status === 'pending') && (
                    <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 text-xs">
                      <Clock className="w-3.5 h-3.5" />
                      Running
                    </span>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-x-5 gap-y-1 text-xs text-slate-400">
                  <span>Size: {formatBytes(ds.file_size)}</span>
                  <span>Records: {ds.total_records}</span>
                  <span>Empty: {ds.empty_records}</span>
                  <span>Text Field: <strong className="text-slate-200">{ds.selected_text_column || 'text'}</strong></span>
                  {ds.selected_label_column && (
                    <span>Label Field: <strong className="text-slate-200">{ds.selected_label_column}</strong></span>
                  )}
                  <span>Encoding: {ds.detected_encoding}</span>
                </div>
              </div>

              <div className="flex items-center gap-2.5 flex-wrap shrink-0">
                <button
                  type="button"
                  onClick={() => navigate(`/text-datasets/${ds.id}`)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-100 text-xs font-medium transition"
                >
                  <Eye className="w-3.5 h-3.5 text-indigo-400" />
                  Preview & Configure
                </button>
                {ds.latest_run_id && (
                  <button
                    type="button"
                    onClick={() => navigate(`/text-analysis/${ds.latest_run_id}`)}
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-indigo-600/20 border border-indigo-500/40 hover:bg-indigo-600/30 text-indigo-200 text-xs font-medium transition"
                  >
                    <BarChart3 className="w-3.5 h-3.5" />
                    Detection Results
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => setDeleteTarget(ds)}
                  className="p-2 rounded-xl border border-slate-800 hover:border-rose-500/40 hover:bg-rose-500/10 text-slate-400 hover:text-rose-300 transition"
                  title="Delete text dataset"
                >
                  <Trash2 className="w-4 h-4" />
                </button>
              </div>
            </div>
          ))}
        </div>
      )}

      {deleteTarget && (
        <div className="fixed inset-0 z-50 bg-slate-950/80 backdrop-blur-sm flex items-center justify-center p-4">
          <div className="w-full max-w-md rounded-2xl border border-slate-800 bg-slate-900 p-6 space-y-4 shadow-2xl">
            <h3 className="text-lg font-semibold text-slate-100">Delete Text Dataset?</h3>
            <p className="text-sm text-slate-400">
              Are you sure you want to permanently remove <strong className="text-slate-200">{deleteTarget.filename}</strong> and its Phase 1 text detection runs?
            </p>
            <div className="flex justify-end gap-3 pt-2">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setDeleteTarget(null)}
                className="px-4 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-sm text-slate-200"
              >
                Cancel
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={handleConfirmDelete}
                className="px-4 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-sm font-medium text-white inline-flex items-center gap-2"
              >
                {deleting && <Loader2 className="w-4 h-4 animate-spin" />}
                Delete
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
