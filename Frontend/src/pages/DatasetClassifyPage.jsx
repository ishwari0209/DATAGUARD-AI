import React, { useEffect, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Bot,
  CheckCircle2,
  FileSpreadsheet,
  FileText,
  Loader2,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  confirmDatasetClassification,
  getClassificationStatus,
  retryDatasetClassification,
} from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes } from '../utils/formatters';

export default function DatasetClassifyPage() {
  const { pendingId } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  const toast = useToast();

  const [classification, setClassification] = useState(
    location.state?.classification || null
  );
  const [loading, setLoading] = useState(!location.state?.classification);
  const [retrying, setRetrying] = useState(false);
  const [confirming, setConfirming] = useState(false);
  const [error, setError] = useState('');

  const [selectedType, setSelectedType] = useState('');
  const [selectedTextColumn, setSelectedTextColumn] = useState('');
  const [selectedLabelColumn, setSelectedLabelColumn] = useState('');
  const [datasetName, setDatasetName] = useState('');

  const syncSelectionFromClassification = (data) => {
    if (!data) return;
    setDatasetName((prev) => prev || data.filename || '');
    if (data.detected_type === 'tabular' || data.detected_type === 'text') {
      setSelectedType(data.detected_type);
    } else if (data.supported_types?.length === 1) {
      setSelectedType(data.supported_types[0]);
    }
    setSelectedTextColumn(data.recommended_text_column || '');
    setSelectedLabelColumn(data.recommended_label_column || '');
  };

  useEffect(() => {
    let active = true;
    let timer = null;

    if (location.state?.classification) {
      syncSelectionFromClassification(location.state.classification);
    }

    const pollStatus = async () => {
      try {
        const data = await getClassificationStatus(pendingId);
        if (!active) return;
        setClassification(data);
        setLoading(false);

        if (data.status === 'pending' || data.status === 'processing') {
          setDatasetName((prev) => prev || data.filename || '');
          timer = setTimeout(pollStatus, 900);
        } else {
          syncSelectionFromClassification(data);
        }
      } catch (err) {
        if (active) {
          setError(extractApiError(err, 'Unable to load dataset classification status.'));
          setLoading(false);
        }
      }
    };

    pollStatus();
    return () => {
      active = false;
      if (timer) clearTimeout(timer);
    };
  }, [pendingId]); // eslint-disable-line react-hooks/exhaustive-deps

  const handleRetry = async () => {
    if (retrying) return;
    try {
      setRetrying(true);
      setError('');
      const updated = await retryDatasetClassification(pendingId);
      setClassification(updated);
      toast.info('Re-running dataset type detection on preserved upload.', 'Retrying Classification');

      const pollAfterRetry = async () => {
        const data = await getClassificationStatus(pendingId);
        setClassification(data);
        if (data.status === 'pending' || data.status === 'processing') {
          setTimeout(pollAfterRetry, 900);
        } else {
          syncSelectionFromClassification(data);
          setRetrying(false);
        }
      };
      setTimeout(pollAfterRetry, 700);
    } catch (err) {
      setError(extractApiError(err, 'Failed to retry classification.'));
      setRetrying(false);
    }
  };

  const handleConfirm = async () => {
    if (!selectedType) {
      setError('Please choose Tabular or Text analysis pipeline before proceeding.');
      return;
    }
    try {
      setConfirming(true);
      setError('');
      const res = await confirmDatasetClassification(pendingId, {
        confirmed_type: selectedType,
        selected_text_column:
          selectedType === 'text' ? selectedTextColumn || undefined : undefined,
        selected_label_column:
          selectedType === 'text' ? selectedLabelColumn || '' : undefined,
        dataset_name: datasetName || undefined,
      });
      toast.success(
        `Confirmed as ${res.confirmed_type.toUpperCase()} dataset. Routing to preview & ${res.selected_agents.length} detection agents.`,
        'Classification Confirmed'
      );
      navigate(res.preview_path);
    } catch (err) {
      const msg = extractApiError(err, 'Failed to confirm classification.');
      setError(msg);
      toast.error(msg, 'Confirmation Failed');
      setConfirming(false);
    }
  };

  if (loading && !classification) {
    return (
      <DashboardLayout>
        <div className="flex items-center justify-center gap-3 rounded-2xl border border-sky-200/80 bg-white/95 p-16 shadow-card text-sm text-ink-muted">
          <Loader2 className="h-5 w-5 animate-spin text-sky-600" />
          <span>Checking upload and classification status...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (!classification) {
    return (
      <DashboardLayout>
        <div className="space-y-4">
          <Link
            to="/datasets/upload"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700"
          >
            <ArrowLeft className="h-3.5 w-3.5" />
            Back to Upload
          </Link>
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
            {error || 'Classification session not found or already confirmed.'}
          </div>
        </div>
      </DashboardLayout>
    );
  }

  if (classification.status === 'pending' || classification.status === 'processing') {
    return (
      <DashboardLayout>
        <PageTransition className="max-w-3xl mx-auto space-y-6">
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-8 shadow-card space-y-5">
            <div className="flex items-center gap-3.5">
              <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#EAF6FF] text-sky-600">
                <Loader2 className="h-6 w-6 animate-spin" />
              </div>
              <div>
                <h1 className="text-xl font-bold text-[#101828]">
                  Dataset Uploaded — Inspecting Type &amp; Structure
                </h1>
                <p className="text-xs text-ink-muted mt-0.5">
                  File <strong className="text-[#101828]">{classification.filename}</strong> ({formatBytes(classification.file_size)}) is safely stored.
                </p>
              </div>
            </div>

            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 flex flex-wrap items-center justify-between gap-3 text-xs">
              <div>
                <span className="text-ink-subtle">Classification Status: </span>
                <span className="inline-flex items-center rounded-full bg-sky-100 px-2.5 py-0.5 font-semibold capitalize text-sky-800">
                  {classification.status}
                </span>
              </div>
              <div>
                <span className="text-ink-subtle">Current Stage: </span>
                <strong className="capitalize text-[#101828]">{classification.current_stage}</strong>
              </div>
            </div>

            <p className="text-xs text-ink-subtle">
              Upload completed independently of classification so large datasets never time out. This view will update automatically as soon as column &amp; content analysis finishes.
            </p>
          </div>
        </PageTransition>
      </DashboardLayout>
    );
  }

  const supported = classification.supported_types || ['tabular', 'text'];
  const availableCols = classification.available_columns || [];
  const pipelines = classification.candidate_pipelines || {};
  const sampleRows = classification.sample_preview || [];
  const sampleCols = sampleRows.length > 0 ? Object.keys(sampleRows[0]) : availableCols;
  const isFailed = classification.status === 'failed';

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <Link
              to="/datasets/upload"
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Upload Another File
            </Link>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828]">
              Classification Confirmation
            </h1>
            <p className="mt-1 text-sm text-ink-muted">
              Review DataGuard AI&apos;s detected dataset type, reasoning, and agent pipeline before previewing or running analysis.
            </p>
          </div>
          <button
            type="button"
            disabled={confirming || !selectedType}
            onClick={handleConfirm}
            className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#101828] px-5 py-3 text-sm font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-50"
          >
            {confirming ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                Provisioning Pipeline...
              </>
            ) : (
              <>
                Confirm &amp; Preview Dataset
                <ArrowRight className="h-4 w-4 text-brand-400" />
              </>
            )}
          </button>
        </div>

        {isFailed && (
          <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 rounded-2xl border border-amber-200 bg-amber-50 p-4 text-xs text-amber-900">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
              <div>
                <p className="font-bold">Automatic classification encountered an issue (uploaded file preserved)</p>
                <p className="mt-0.5">{classification.error_message}</p>
                <p className="mt-1 text-amber-800">
                  You can retry classification automatically or select Tabular / Text manually below without re-uploading.
                </p>
              </div>
            </div>
            <button
              type="button"
              disabled={retrying}
              onClick={handleRetry}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl border border-amber-300 bg-white px-4 py-2 font-semibold text-amber-900 hover:bg-amber-100"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${retrying ? 'animate-spin' : ''}`} />
              Retry Classification
            </button>
          </div>
        )}

        {error && (
          <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Classification Summary Card */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5">
          <div className="grid grid-cols-1 gap-4 md:grid-cols-4">
            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">Dataset</p>
              <input
                type="text"
                value={datasetName}
                onChange={(e) => setDatasetName(e.target.value)}
                className="mt-1 w-full rounded-lg border border-sky-200 bg-white px-2.5 py-1 text-sm font-bold text-[#101828] focus:border-brand-400 focus:outline-none"
              />
              <p className="mt-1 text-[11px] text-ink-subtle uppercase">
                {classification.file_type} &bull; {formatBytes(classification.file_size)}
                {classification.duration_ms ? ` • ${Math.round(classification.duration_ms)} ms` : ''}
              </p>
            </div>

            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">Detected Type</p>
              <div className="mt-1.5 flex items-center gap-2">
                {isFailed || classification.detected_type === 'ambiguous' || !classification.detected_type ? (
                  <span className="inline-flex items-center gap-1 rounded-full bg-amber-100 px-3 py-1 text-xs font-bold text-amber-800">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Manual Selection Needed
                  </span>
                ) : (
                  <span className="inline-flex items-center gap-1.5 rounded-full bg-[#101828] px-3 py-1 text-xs font-bold uppercase text-white">
                    <Sparkles className="h-3.5 w-3.5 text-brand-400" />
                    {classification.detected_type}
                  </span>
                )}
              </div>
              {classification.is_mixed && (
                <p className="mt-1.5 text-[11px] font-medium text-amber-700">
                  Mixed structured + free-text columns detected
                </p>
              )}
            </div>

            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">Confidence</p>
              <p className="mt-1.5 text-xl font-bold text-[#101828]">
                {classification.confidence !== null && classification.confidence !== undefined
                  ? `${Math.round(classification.confidence * 100)}%`
                  : 'N/A'}
              </p>
              <p className="mt-0.5 text-[11px] text-ink-subtle">
                {classification.confidence !== null && classification.confidence !== undefined
                  ? 'Derived from content & column profile'
                  : 'Manual confirmation required'}
              </p>
            </div>

            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">Content Signals</p>
              <p className="mt-1.5 text-xs text-[#101828]">
                Columns: <strong>{availableCols.length}</strong>
              </p>
              <p className="mt-0.5 text-[11px] text-ink-muted">
                Numeric: {classification.signals?.numeric_like_columns?.length ?? 0} &bull; Free-Text:{' '}
                {classification.signals?.free_text_columns?.length ?? 0}
              </p>
            </div>
          </div>

          {classification.classification_reason && (
            <div className="rounded-xl border border-sky-200/80 bg-[#F4FAFF] p-4">
              <p className="text-xs font-bold text-[#101828]">Classification Reason</p>
              <p className="mt-1 text-sm text-ink-muted">{classification.classification_reason}</p>
            </div>
          )}
        </div>

        {/* Pipeline Selection / Manual Override */}
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {[
            {
              key: 'tabular',
              title: 'Tabular Data Quality Pipeline',
              desc: 'Structured numerical, categorical, duplicate key, anomaly & automated repair agents.',
              icon: FileSpreadsheet,
              agents: pipelines.tabular || [],
              supported: supported.includes('tabular'),
            },
            {
              key: 'text',
              title: 'Text Data Quality Pipeline',
              desc: 'Missing text, exact/normalized/semantic duplicates, noise, spelling/grammar & label validation.',
              icon: FileText,
              agents: pipelines.text || [],
              supported: supported.includes('text'),
            },
          ].map((opt) => {
            const Icon = opt.icon;
            const isSelected = selectedType === opt.key;
            return (
              <button
                key={opt.key}
                type="button"
                disabled={!opt.supported}
                onClick={() => opt.supported && setSelectedType(opt.key)}
                className={`text-left rounded-2xl border p-6 transition-all ${
                  !opt.supported
                    ? 'cursor-not-allowed border-slate-200 bg-slate-50 opacity-55'
                    : isSelected
                    ? 'border-[#101828] bg-white shadow-sky-glow ring-2 ring-brand-400/35'
                    : 'border-sky-200/80 bg-white/95 hover:border-sky-300 shadow-card'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-3">
                    <div
                      className={`flex h-10 w-10 items-center justify-center rounded-xl ${
                        isSelected
                          ? 'bg-[#101828] text-brand-400'
                          : 'bg-[#EAF6FF] text-sky-600'
                      }`}
                    >
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <h2 className="text-sm font-bold text-[#101828]">{opt.title}</h2>
                      <p className="text-xs text-ink-muted">{opt.desc}</p>
                    </div>
                  </div>
                  {isSelected && (
                    <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                      <CheckCircle2 className="h-3.5 w-3.5" />
                      Selected
                    </span>
                  )}
                </div>

                {!opt.supported && (
                  <p className="mt-3 text-[11px] font-medium text-rose-600">
                    Format .{classification.file_type} is not supported by this pipeline.
                  </p>
                )}

                <div className="mt-4 space-y-1.5 border-t border-sky-100 pt-3">
                  <p className="text-[11px] font-semibold uppercase text-ink-subtle flex items-center gap-1.5">
                    <Bot className="h-3.5 w-3.5 text-sky-600" />
                    Agents That Will Execute
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {opt.agents.map((ag) => (
                      <span
                        key={ag}
                        className="rounded-md border border-sky-100 bg-[#F7FBFF] px-2 py-0.5 text-[11px] font-medium text-[#101828]"
                      >
                        {ag}
                      </span>
                    ))}
                  </div>
                </div>
              </button>
            );
          })}
        </div>

        {/* Text Column Selection for Mixed / CSV / JSON Text Selection */}
        {selectedType === 'text' && availableCols.length > 0 && classification.file_type !== 'txt' && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
            <h2 className="text-sm font-bold text-[#101828]">
              Select Primary Text Column &amp; Optional Label Column
            </h2>
            <p className="mt-0.5 text-xs text-ink-muted">
              Choose which field holds the text records to analyze (helpful for CSV or mixed datasets with structured metadata).
            </p>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                  Primary Text Column
                </label>
                <select
                  value={selectedTextColumn}
                  onChange={(e) => setSelectedTextColumn(e.target.value)}
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                >
                  {availableCols.map((col) => (
                    <option key={col} value={col}>
                      {col}
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                  Optional Label / Category Column
                </label>
                <select
                  value={selectedLabelColumn}
                  onChange={(e) => setSelectedLabelColumn(e.target.value)}
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                >
                  <option value="">None (no label column)</option>
                  {availableCols
                    .filter((col) => col !== selectedTextColumn)
                    .map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                </select>
              </div>
            </div>
          </div>
        )}

        {/* Quick Sample Preview */}
        {sampleRows.length > 0 && (
          <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
            <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-3.5">
              <h2 className="text-sm font-bold text-[#101828]">Sample Records Inspected</h2>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    {sampleCols.map((col) => (
                      <th key={col} className="px-4 py-2.5 font-semibold whitespace-nowrap">
                        {col}
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100 bg-white">
                  {sampleRows.map((row, idx) => (
                    <tr key={idx} className="hover:bg-[#F5FAFF]">
                      {sampleCols.map((col) => (
                        <td
                          key={col}
                          className="max-w-xs truncate px-4 py-2.5 text-[#101828]"
                          title={row[col] ?? ''}
                        >
                          {row[col] ?? <span className="text-ink-subtle italic">null</span>}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </PageTransition>
    </DashboardLayout>
  );
}
