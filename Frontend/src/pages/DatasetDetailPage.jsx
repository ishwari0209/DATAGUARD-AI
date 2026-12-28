import React, { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import { AlertCircle, ArrowLeft, BarChart3, Play, Trash2 } from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import DatasetPreviewTable from '../components/datasets/DatasetPreviewTable';
import ConfirmModal from '../components/common/ConfirmModal';
import { PageTransition, SkeletonBlock, TableSkeleton } from '../components/common/MotionPrimitives';
import { listDatasetAnalyses } from '../services/analysisService';
import { deleteDataset, getDatasetPreview } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';

export default function DatasetDetailPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const toast = useToast();

  const [previewLimit, setPreviewLimit] = useState(20);
  const [data, setData] = useState(null);
  const [latestRun, setLatestRun] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const [confirmOpen, setConfirmOpen] = useState(false);
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    let active = true;
    async function loadPreview() {
      setLoading(true);
      setError('');
      try {
        const [res, runs] = await Promise.all([
          getDatasetPreview(id, previewLimit),
          listDatasetAnalyses(id).catch(() => []),
        ]);
        if (!active) return;
        setData(res);
        setLatestRun(runs?.[0] || null);
      } catch (err) {
        if (!active) return;
        setError(extractApiError(err, 'Unable to load dataset preview.'));
      } finally {
        if (active) setLoading(false);
      }
    }
    loadPreview();
    return () => {
      active = false;
    };
  }, [id, previewLimit]);

  const handleDelete = async () => {
    setDeleting(true);
    try {
      await deleteDataset(id);
      toast.success('Dataset deleted permanently.', 'Deleted');
      navigate('/datasets', { replace: true });
    } catch (err) {
      toast.error(extractApiError(err, 'Unable to delete dataset.'));
      setDeleting(false);
    }
  };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <Link
              to="/datasets"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Datasets
            </Link>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828]">
              {data?.dataset?.filename || 'Dataset Preview'}
            </h1>
          </div>

          {data && (
            <div className="flex flex-wrap items-center gap-2.5">
              <Link
                to={`/datasets/${id}/analysis?start=1`}
                className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
              >
                <Play className="h-3.5 w-3.5 text-brand-400" />
                Analyze Dataset
              </Link>

              {latestRun && latestRun.status === 'completed' && (
                <Link
                  to={`/analysis/${latestRun.id}`}
                  className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#EAF6FF] px-3.5 py-2 text-xs font-semibold text-sky-800 transition-colors hover:bg-sky-100"
                >
                  <BarChart3 className="h-3.5 w-3.5 text-sky-600" />
                  View Latest Report
                </Link>
              )}

              <div className="inline-flex items-center rounded-xl border border-sky-200 bg-[#F5FAFF] p-1 text-xs">
                {[10, 20].map((limitOpt) => (
                  <button
                    key={limitOpt}
                    type="button"
                    onClick={() => setPreviewLimit(limitOpt)}
                    className={`rounded-lg px-3 py-1.5 font-semibold transition-colors ${
                      previewLimit === limitOpt
                        ? 'bg-[#101828] text-white shadow-sm'
                        : 'text-ink-muted hover:text-[#101828]'
                    }`}
                  >
                    {limitOpt} rows
                  </button>
                ))}
              </div>
              <button
                type="button"
                onClick={() => setConfirmOpen(true)}
                className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-white px-4 py-2 text-xs font-semibold text-rose-600 transition-colors hover:bg-rose-50"
              >
                <Trash2 className="h-3.5 w-3.5" />
                Delete Dataset
              </button>
            </div>
          )}
        </div>

        {loading ? (
          <div className="space-y-5">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-5">
              {Array.from({ length: 5 }).map((_, i) => (
                <div
                  key={i}
                  className="rounded-2xl border border-sky-200/80 bg-white p-4"
                >
                  <SkeletonBlock className="h-3 w-20" />
                  <SkeletonBlock className="mt-2.5 h-5 w-28" />
                </div>
              ))}
            </div>
            <div className="rounded-2xl border border-sky-200/80 bg-white">
              <TableSkeleton rows={6} columns={5} />
            </div>
          </div>
        ) : error ? (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-8 text-center">
            <AlertCircle className="mx-auto h-8 w-8 text-rose-600" />
            <h2 className="mt-3 text-base font-semibold text-rose-900">
              Dataset Unavailable
            </h2>
            <p className="mt-1 text-xs text-rose-700">{error}</p>
            <Link
              to="/datasets"
              className="mt-4 inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white"
            >
              Return to Datasets
            </Link>
          </div>
        ) : (
          <DatasetPreviewTable
            dataset={data.dataset}
            columns={data.columns}
            rows={data.rows}
            previewRowCount={data.preview_row_count}
            csvDelimiter={data.csv_delimiter}
            csvDelimiterLabel={data.csv_delimiter_label}
          />
        )}
      </PageTransition>

      <ConfirmModal
        isOpen={confirmOpen}
        title="Delete Dataset"
        description={
          data?.dataset
            ? `Permanently delete "${data.dataset.filename}"? This action cannot be undone.`
            : ''
        }
        confirmLabel="Delete Dataset"
        loading={deleting}
        onConfirm={handleDelete}
        onCancel={() => !deleting && setConfirmOpen(false)}
      />
    </DashboardLayout>
  );
}
