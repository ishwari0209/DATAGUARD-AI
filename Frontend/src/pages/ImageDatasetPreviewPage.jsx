import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Image as ImageIcon,
  Layers,
  Loader2,
  Play,
  SlidersHorizontal,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import AuthorizedImage from '../components/common/AuthorizedImage';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  configureMultimodalColumns,
  previewImageDataset,
  startImageAnalysis,
} from '../services/imageDatasetService';
import { extractApiError } from '../services/api';
import { formatBytes } from '../utils/formatters';

export default function ImageDatasetPreviewPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [preview, setPreview] = useState(null);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [savingCols, setSavingCols] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

  const [imageColumn, setImageColumn] = useState('');
  const [textColumn, setTextColumn] = useState('');
  const [labelColumn, setLabelColumn] = useState('');
  const [validLabelsInput, setValidLabelsInput] = useState('');
  const [blurThreshold, setBlurThreshold] = useState(80);
  const [minWidth, setMinWidth] = useState(64);
  const [minHeight, setMinHeight] = useState(64);
  const [nearSimPercent, setNearSimPercent] = useState(90);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        setLoading(true);
        setError('');
        const data = await previewImageDataset(id, page, 24);
        if (!active) return;
        setPreview(data);
        setImageColumn(data.dataset?.selected_image_column || '');
        setTextColumn(data.dataset?.selected_text_column || '');
        setLabelColumn(data.dataset?.selected_label_column || '');
      } catch (err) {
        if (active) setError(extractApiError(err, 'Failed to load image dataset preview.'));
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [id, page]);

  const handleSaveColumns = async () => {
    try {
      setSavingCols(true);
      setError('');
      const updated = await configureMultimodalColumns(id, {
        selectedImageColumn: imageColumn || null,
        selectedTextColumn: textColumn || '',
        selectedLabelColumn: labelColumn || '',
      });
      setPreview(updated);
    } catch (err) {
      setError(extractApiError(err, 'Failed to update multimodal columns.'));
    } finally {
      setSavingCols(false);
    }
  };

  const handleStartAnalysis = async () => {
    try {
      setStarting(true);
      setError('');
      const validLabels = validLabelsInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

      const run = await startImageAnalysis(id, {
        image_column: imageColumn || undefined,
        text_column: textColumn || '',
        label_column: labelColumn || '',
        valid_labels: validLabels,
        blur_threshold: Number(blurThreshold),
        min_width: Number(minWidth),
        min_height: Number(minHeight),
        near_duplicate_threshold: Math.min(0.99, Math.max(0.5, Number(nearSimPercent) / 100)),
      });
      navigate(`/image-analysis/${run.id}`);
    } catch (err) {
      setError(extractApiError(err, 'Failed to start image quality analysis.'));
      setStarting(false);
    }
  };

  if (loading && !preview) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading image dataset preview &amp; thumbnails...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (!preview) {
    return (
      <DashboardLayout>
        <div className="space-y-4">
          <Link to="/datasets" className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700">
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Datasets
          </Link>
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700">
            {error || 'Image dataset could not be loaded.'}
          </div>
        </div>
      </DashboardLayout>
    );
  }

  const { dataset, records = [], total_pages = 1, total_records = 0 } = preview;
  const isMultimodal = dataset.dataset_mode === 'multimodal';
  const stats = dataset.image_stats || {};
  const availableCols = dataset.available_columns || [];

  const statCards = [
    { label: 'Total Records', value: dataset.total_records },
    { label: 'Readable Images', value: stats.readable_images ?? 0 },
    {
      label: 'Corrupted Images',
      value: dataset.corrupted_images ?? 0,
      highlight: (dataset.corrupted_images ?? 0) > 0,
    },
    {
      label: 'Missing Images',
      value: dataset.missing_images ?? 0,
      highlight: (dataset.missing_images ?? 0) > 0,
    },
    { label: 'Dominant Format', value: stats.dominant_format || 'Mixed' },
    { label: 'Dominant Resolution', value: stats.dominant_resolution || 'Varied' },
  ];

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
          <div>
            <Link
              to="/datasets"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800 mb-2"
            >
              <ArrowLeft className="w-3.5 h-3.5" />
              Back to Datasets
            </Link>
            <div className="flex items-center gap-3 flex-wrap">
              <h1 className="text-2xl font-bold text-[#101828] flex items-center gap-2.5">
                {isMultimodal ? (
                  <Layers className="w-6 h-6 text-violet-600" />
                ) : (
                  <ImageIcon className="w-6 h-6 text-emerald-600" />
                )}
                {dataset.filename}
              </h1>
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-semibold uppercase ${
                  isMultimodal ? 'bg-violet-50 text-violet-700' : 'bg-emerald-50 text-emerald-700'
                }`}
              >
                {dataset.dataset_mode} &bull; {dataset.file_type}
              </span>
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-muted mt-1.5">
              <span>Size: <strong className="text-[#101828]">{formatBytes(dataset.file_size)}</strong></span>
              <span>Images: <strong className="text-[#101828]">{dataset.total_images}</strong></span>
              {dataset.metadata_filename && (
                <span>Metadata: <strong className="text-[#101828]">{dataset.metadata_filename}</strong></span>
              )}
              {dataset.latest_run_id && (
                <Link to={`/image-analysis/${dataset.latest_run_id}`} className="font-semibold text-sky-700 hover:underline">
                  View Latest Analysis Run #{dataset.latest_run_id}
                </Link>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={handleStartAnalysis}
            disabled={starting || savingCols}
            className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-[#101828] hover:bg-[#1D2939] disabled:opacity-50 text-white text-sm font-semibold transition shadow-sm shrink-0"
          >
            {starting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 text-brand-400" />}
            Start {isMultimodal ? 'Multimodal' : 'Image'} Analysis
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Stats Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {statCards.map((card) => (
            <div key={card.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
              <p className="text-xs text-ink-subtle">{card.label}</p>
              <p className={`text-xl font-bold mt-1 ${card.highlight ? 'text-rose-700' : 'text-[#101828]'}`}>
                {card.value}
              </p>
            </div>
          ))}
        </div>

        {/* Configuration Card */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <h2 className="text-sm font-bold text-[#101828] flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-sky-600" />
              Configure Image &amp; Multimodal Quality Agent Parameters
            </h2>
            {isMultimodal && availableCols.length > 0 && (
              <button
                type="button"
                onClick={handleSaveColumns}
                disabled={savingCols}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] text-xs font-semibold text-[#101828]"
              >
                {savingCols ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />}
                Update Column Mapping
              </button>
            )}
          </div>

          {isMultimodal && availableCols.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pb-4 border-b border-sky-100">
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Image Path Column</label>
                <select
                  value={imageColumn}
                  onChange={(e) => setImageColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  {availableCols.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Text Column (Optional)</label>
                <select
                  value={textColumn}
                  onChange={(e) => setTextColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  <option value="">None</option>
                  {availableCols.filter((c) => c !== imageColumn).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Label Column (Optional)</label>
                <select
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  <option value="">None</option>
                  {availableCols.filter((c) => c !== imageColumn && c !== textColumn).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Blur Threshold (Laplacian)</label>
              <input
                type="number"
                value={blurThreshold}
                onChange={(e) => setBlurThreshold(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Min Width (px)</label>
              <input
                type="number"
                value={minWidth}
                onChange={(e) => setMinWidth(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Min Height (px)</label>
              <input
                type="number"
                value={minHeight}
                onChange={(e) => setMinHeight(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Near-Dup Similarity Threshold (%)</label>
              <input
                type="number"
                min="50"
                max="99"
                step="1"
                value={nearSimPercent}
                onChange={(e) => setNearSimPercent(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
              <p className="mt-1 text-[11px] text-ink-subtle">pHash near-duplicate threshold (50%–99%, manual review always required)</p>
            </div>
          </div>

          {labelColumn && (
            <div>
              <label className="block text-xs font-semibold text-[#101828] mb-1">
                Valid Labels Allowlist for &quot;{labelColumn}&quot; (optional comma-separated)
              </label>
              <input
                type="text"
                value={validLabelsInput}
                onChange={(e) => setValidLabelsInput(e.target.value)}
                placeholder="e.g. cat, dog, bird"
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
          )}
        </div>

        {/* Gallery (Image-only) or Table (Multimodal) */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 shadow-card overflow-hidden">
          <div className="px-6 py-4 border-b border-sky-100 bg-[#F8FCFF] flex items-center justify-between flex-wrap gap-2">
            <h2 className="text-sm font-bold text-[#101828]">
              {isMultimodal
                ? `Multimodal Records & Linked Images (${total_records} total)`
                : `Image Thumbnail Gallery (${total_records} images)`}
            </h2>
            {total_pages > 1 && (
              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  disabled={page <= 1}
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  className="rounded-lg border border-sky-200 bg-white p-1.5 disabled:opacity-40"
                >
                  <ChevronLeft className="h-4 w-4" />
                </button>
                <span className="font-semibold text-[#101828]">
                  Page {page} / {total_pages}
                </span>
                <button
                  type="button"
                  disabled={page >= total_pages}
                  onClick={() => setPage((p) => Math.min(total_pages, p + 1))}
                  className="rounded-lg border border-sky-200 bg-white p-1.5 disabled:opacity-40"
                >
                  <ChevronRight className="h-4 w-4" />
                </button>
              </div>
            )}
          </div>

          {!isMultimodal ? (
            <div className="p-6 grid grid-cols-2 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-6 gap-4">
              {records.map((rec) => (
                <div
                  key={rec.record_id}
                  className="rounded-xl border border-sky-100 bg-[#F9FCFF] overflow-hidden flex flex-col"
                >
                  <div className="aspect-square bg-slate-100 relative overflow-hidden">
                    <AuthorizedImage src={rec.thumbnail_url} alt={rec.filename} />
                    <span
                      className={`absolute top-2 right-2 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                        rec.is_readable
                          ? 'bg-emerald-500/90 text-white'
                          : 'bg-rose-600/90 text-white'
                      }`}
                    >
                      {rec.is_readable ? rec.detected_format || 'OK' : rec.is_corrupted ? 'Corrupt' : 'Missing'}
                    </span>
                  </div>
                  <div className="p-2.5 text-[11px] space-y-0.5">
                    <p className="font-semibold text-[#101828] truncate" title={rec.source_url || rec.relative_path || rec.filename}>
                      {rec.source_url || rec.relative_path || rec.filename}
                    </p>
                    {rec.fetch_status && rec.fetch_status !== 'fetched' && (
                      <p className="text-[10px] font-medium text-rose-600 truncate" title={rec.error_reason || rec.fetch_status}>
                        {rec.fetch_status}
                      </p>
                    )}
                    <p className="text-ink-subtle font-mono">
                      {rec.dimensions || 'N/A'} &bull; {rec.color_mode || '—'}
                    </p>
                    <p className="text-ink-subtle">{formatBytes(rec.file_size)}</p>
                  </div>
                </div>
              ))}
            </div>
          ) : (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle border-b border-sky-100">
                  <tr>
                    <th className="px-4 py-3 font-semibold">Preview</th>
                    <th className="px-4 py-3 font-semibold">Record / Row</th>
                    <th className="px-4 py-3 font-semibold">Image Path &amp; Specs</th>
                    {dataset.selected_text_column && (
                      <th className="px-4 py-3 font-semibold">Text ({dataset.selected_text_column})</th>
                    )}
                    {dataset.selected_label_column && (
                      <th className="px-4 py-3 font-semibold">Label ({dataset.selected_label_column})</th>
                    )}
                    <th className="px-4 py-3 font-semibold">Metadata</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {records.map((rec) => (
                    <tr key={rec.record_id} className="hover:bg-[#F5FAFF] align-top">
                      <td className="px-4 py-3">
                        <div className="h-14 w-14 rounded-lg overflow-hidden border border-sky-100">
                          <AuthorizedImage src={rec.thumbnail_url} alt={rec.filename} />
                        </div>
                      </td>
                      <td className="px-4 py-3 font-mono whitespace-nowrap">
                        <div className="font-semibold text-sky-700">{rec.record_id}</div>
                        <div className="text-ink-subtle">Row {rec.row_number}</div>
                      </td>
                      <td className="px-4 py-3">
                        <div className="font-semibold text-[#101828] break-all max-w-xs">
                          {rec.source_url || rec.relative_path || <span className="text-rose-600 italic">[missing path]</span>}
                        </div>
                        <div className="text-[11px] text-ink-subtle">
                          {rec.is_readable
                            ? `${rec.detected_format} • ${rec.dimensions} • ${rec.color_mode}`
                            : rec.error_reason || 'Unreadable'}
                        </div>
                      </td>
                      {dataset.selected_text_column && (
                        <td className="px-4 py-3 max-w-xs break-words text-[#101828]">
                          {rec.text_value || <span className="text-ink-subtle italic">empty</span>}
                        </td>
                      )}
                      {dataset.selected_label_column && (
                        <td className="px-4 py-3 whitespace-nowrap">
                          {rec.label ? (
                            <span className="rounded bg-[#EAF6FF] px-2 py-0.5 font-medium text-sky-800">
                              {rec.label}
                            </span>
                          ) : (
                            <span className="text-rose-600 italic">[missing]</span>
                          )}
                        </td>
                      )}
                      <td className="px-4 py-3 text-[11px] text-ink-muted max-w-xs truncate">
                        {JSON.stringify(rec.raw_record)}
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
