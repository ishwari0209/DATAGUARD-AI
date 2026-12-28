import React, { useEffect, useRef, useState } from 'react';
import { Link, useLocation, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  ArrowRight,
  Bot,
  CheckCircle2,
  FileSpreadsheet,
  FileText,
  Image as ImageIcon,
  Layers,
  Loader2,
  MessageSquare,
  RefreshCw,
  Sparkles,
  Volume2,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  confirmDatasetClassification,
  getClassificationStatus,
  previewCsvDelimiter,
  retryDatasetClassification,
} from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes } from '../utils/formatters';

const PIPELINE_CATALOG = {
  tabular: {
    key: 'tabular',
    title: 'Tabular Data Quality Pipeline',
    desc: 'Structured numerical, categorical, duplicate key, anomaly & automated repair agents.',
    icon: FileSpreadsheet,
  },
  text: {
    key: 'text',
    title: 'Text Data Quality Pipeline',
    desc: 'Missing text, exact/normalized/semantic duplicates, noise, spelling/grammar & label validation.',
    icon: FileText,
  },
  image: {
    key: 'image',
    title: 'Image Data Quality Pipeline',
    desc: 'Missing/corrupted images, SHA-256 & pHash duplicates, blur/exposure/noise, format & label checks.',
    icon: ImageIcon,
  },
  audio: {
    key: 'audio',
    title: 'Audio Data Quality Pipeline',
    desc: 'Missing/corrupted audio, container signature & format checks, duration/sample-rate consistency, duplicates & metadata validation.',
    icon: Volume2,
  },
  multimodal: {
    key: 'multimodal',
    title: 'Multimodal Data Quality Pipeline',
    desc: 'Coordinates shared Image Agents, DuplicateTextAgent, and Tabular Metadata Agents without duplicate scans.',
    icon: Layers,
  },
  conversational: {
    key: 'conversational',
    title: 'Conversational Data Quality Pipeline',
    desc: 'Coordinates reused Text Quality Agents with Conversation Structure & Consistency Agents via LangGraph.',
    icon: MessageSquare,
  },
};

const CSV_DELIMITER_OPTIONS = [
  { value: ',', label: 'Comma (,)' },
  { value: ';', label: 'Semicolon (;)' },
  { value: '\t', label: 'Tab (\\t)' },
  { value: '|', label: 'Pipe (|)' },
];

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
  const [selectedImageColumn, setSelectedImageColumn] = useState('');
  const [selectedAudioColumn, setSelectedAudioColumn] = useState('');
  const [selectedTextColumn, setSelectedTextColumn] = useState('');
  const [selectedLabelColumn, setSelectedLabelColumn] = useState('');
  const [selectedConversationColumn, setSelectedConversationColumn] = useState('');
  const [selectedTurnColumn, setSelectedTurnColumn] = useState('');
  const [selectedSpeakerColumn, setSelectedSpeakerColumn] = useState('');
  const [selectedTimestampColumn, setSelectedTimestampColumn] = useState('');
  const [selectedDelimiter, setSelectedDelimiter] = useState('');
  const [updatingDelimiter, setUpdatingDelimiter] = useState(false);
  const [datasetName, setDatasetName] = useState('');
  const manualDelimiterOverrideRef = useRef(false);

  const syncSelectionFromClassification = (data) => {
    if (!data) return;
    setDatasetName((prev) => prev || data.filename || '');
    const isAmbiguousDelim = Boolean(data.delimiter_ambiguous);
    if (isAmbiguousDelim) {
      setSelectedDelimiter('');
    } else if (data.csv_delimiter) {
      setSelectedDelimiter(data.csv_delimiter);
    } else {
      setSelectedDelimiter('');
    }
    if (['tabular', 'text', 'image', 'audio', 'multimodal', 'conversational'].includes(data.detected_type)) {
      setSelectedType(data.detected_type);
    } else if (data.supported_types?.length === 1) {
      setSelectedType(data.supported_types[0]);
    } else {
      setSelectedType('');
    }
    const convSchema = data.signals?.conversation_schema || {};
    setSelectedImageColumn(data.recommended_image_column || '');
    setSelectedAudioColumn(data.recommended_audio_column || '');
    setSelectedTextColumn(convSchema.message_column || data.recommended_text_column || '');
    setSelectedLabelColumn(data.recommended_label_column || '');
    setSelectedConversationColumn(convSchema.conversation_column || '');
    setSelectedTurnColumn(convSchema.turn_column || '');
    setSelectedSpeakerColumn(convSchema.speaker_column || data.recommended_label_column || '');
    setSelectedTimestampColumn(convSchema.timestamp_column || '');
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
        if (!active || manualDelimiterOverrideRef.current) return;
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

  const handleDelimiterChange = async (newDelimiter) => {
    setSelectedDelimiter(newDelimiter);
    if (!newDelimiter || updatingDelimiter) return;
    manualDelimiterOverrideRef.current = true;
    try {
      setUpdatingDelimiter(true);
      setError('');
      const updated = await previewCsvDelimiter(pendingId, newDelimiter);
      setClassification(updated);
      syncSelectionFromClassification(updated);
      setSelectedDelimiter(updated.csv_delimiter || newDelimiter);
      toast.info(
        `Preview updated with ${updated.csv_delimiter_label || newDelimiter} (${(updated.available_columns || []).length} columns).`,
        'Delimiter Updated'
      );
    } catch (err) {
      const msg = extractApiError(err, 'Failed to parse CSV with selected delimiter.');
      setError(msg);
      toast.error(msg, 'Delimiter Preview Failed');
    } finally {
      setUpdatingDelimiter(false);
    }
  };

  const handleConfirm = async () => {
    if (!selectedType) {
      setError('Please choose a dataset pipeline before proceeding.');
      return;
    }
    if (classification?.delimiter_ambiguous && !selectedDelimiter) {
      setError('CSV delimiter detection was ambiguous. Please select a delimiter before confirming.');
      return;
    }
    try {
      setConfirming(true);
      setError('');
      const res = await confirmDatasetClassification(pendingId, {
        confirmed_type: selectedType,
        selected_delimiter: isCsvUpload ? selectedDelimiter || undefined : undefined,
        selected_image_column:
          selectedType === 'multimodal' || selectedType === 'image'
            ? selectedImageColumn || undefined
            : undefined,
        selected_audio_column:
          selectedType === 'multimodal' || selectedType === 'audio'
            ? selectedAudioColumn || undefined
            : undefined,
        selected_text_column:
          selectedType === 'text' || selectedType === 'multimodal' || selectedType === 'conversational'
            ? selectedTextColumn || undefined
            : undefined,
        selected_label_column:
          selectedType === 'text' || selectedType === 'multimodal'
            ? selectedLabelColumn || ''
            : undefined,
        selected_conversation_column:
          selectedType === 'conversational' ? selectedConversationColumn || '' : undefined,
        selected_turn_column:
          selectedType === 'conversational' ? selectedTurnColumn || '' : undefined,
        selected_speaker_column:
          selectedType === 'conversational' ? selectedSpeakerColumn || '' : undefined,
        selected_timestamp_column:
          selectedType === 'conversational' ? selectedTimestampColumn || '' : undefined,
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

  const supported = classification.supported_types?.length
    ? classification.supported_types
    : classification.detected_type && PIPELINE_CATALOG[classification.detected_type]
    ? [classification.detected_type]
    : ['tabular', 'text'];
  const availableCols = classification.available_columns || [];
  const pipelines = classification.candidate_pipelines || {};
  const sampleRows = classification.sample_preview || [];
  const sampleCols = sampleRows.length > 0 ? Object.keys(sampleRows[0]) : availableCols;
  const isFailed = classification.status === 'failed';
  const isCsvUpload = (classification.file_type || '').toLowerCase() === 'csv';
  const isDelimiterAmbiguous = Boolean(classification.delimiter_ambiguous);
  const concreteDetectedType =
    classification.detected_type && PIPELINE_CATALOG[classification.detected_type]
      ? classification.detected_type
      : '';
  const activePipelineKey =
    (selectedType && PIPELINE_CATALOG[selectedType] ? selectedType : '') || concreteDetectedType;
  const activePipeline = activePipelineKey ? PIPELINE_CATALOG[activePipelineKey] : null;
  const activeAgents = activePipelineKey ? pipelines[activePipelineKey] || [] : [];
  const canSwitchType = supported.length > 1 || !concreteDetectedType || isFailed;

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
            disabled={confirming || updatingDelimiter || !selectedType || (isDelimiterAmbiguous && !selectedDelimiter)}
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

        {isDelimiterAmbiguous && (
          <div
            data-testid="ambiguous-delimiter-banner"
            className="flex items-start gap-2.5 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div>
              <p className="font-bold">CSV delimiter detection is ambiguous</p>
              <p className="mt-0.5">
                Multiple candidate delimiters could separate columns in this file. Please choose the exact delimiter in the Dataset card to re-preview columns and confirm before running agents.
              </p>
            </div>
          </div>
        )}

        {(classification.signals?.missing_audio_count > 0 ||
          classification.signals?.unmatched_audio_count > 0 ||
          (classification.signals?.metadata_file &&
            classification.signals?.audio_count > 0 &&
            classification.signals?.sample_matched_audio === 0)) && (
          <div
            data-testid="audio-alignment-warning"
            className="flex items-start gap-2.5 rounded-2xl border border-amber-300 bg-amber-50 p-4 text-xs text-amber-900"
          >
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-700" />
            <div className="space-y-1">
              <p className="font-bold">Audio &amp; Metadata Alignment Validation Warning</p>
              {classification.signals?.missing_audio_count > 0 && (
                <p>
                  Missing referenced audio file(s) ({classification.signals.missing_audio_count}):{' '}
                  <span className="font-mono">
                    {(classification.signals.missing_audio_files || []).join(', ')}
                  </span>
                </p>
              )}
              {classification.signals?.unmatched_audio_count > 0 && (
                <p>
                  Unmatched uploaded audio file(s) ({classification.signals.unmatched_audio_count}):{' '}
                  <span className="font-mono">
                    {(classification.signals.unmatched_audio_files || []).join(', ')}
                  </span>
                </p>
              )}
              {classification.signals?.metadata_file &&
                classification.signals?.audio_count > 0 &&
                classification.signals?.sample_matched_audio === 0 && (
                  <p>
                    No audio files matched metadata file{' '}
                    <strong className="font-mono">{classification.signals.metadata_file}</strong>. Verify the Audio Reference Column or uploaded filenames before confirming.
                  </p>
                )}
            </div>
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
                {classification.csv_delimiter_label && !isDelimiterAmbiguous
                  ? ` • ${classification.csv_delimiter_label}`
                  : ''}
                {classification.duration_ms ? ` • ${Math.round(classification.duration_ms)} ms` : ''}
              </p>
              {isCsvUpload && (
                <div className="mt-2.5" data-testid="csv-delimiter-control">
                  <label
                    htmlFor="csv-delimiter-select"
                    className="block text-[10px] font-semibold uppercase text-ink-subtle mb-1"
                  >
                    {isDelimiterAmbiguous ? 'Select CSV Delimiter (Required)' : 'Detected Delimiter'}
                  </label>
                  <select
                    id="csv-delimiter-select"
                    aria-label="CSV Delimiter"
                    value={selectedDelimiter}
                    disabled={updatingDelimiter}
                    onChange={(e) => handleDelimiterChange(e.target.value)}
                    className={`h-8 w-full rounded-lg border px-2.5 text-xs font-semibold text-[#101828] focus:border-brand-400 focus:outline-none ${
                      isDelimiterAmbiguous && !selectedDelimiter
                        ? 'border-amber-400 bg-amber-50'
                        : 'border-sky-200 bg-white'
                    }`}
                  >
                    {!selectedDelimiter && (
                      <option value="">
                        {isDelimiterAmbiguous ? 'Choose delimiter...' : 'Select delimiter...'}
                      </option>
                    )}
                    {CSV_DELIMITER_OPTIONS.map((opt) => (
                      <option key={opt.value} value={opt.value}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
              )}
            </div>

            <div className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">Detected Type</p>
              <div className="mt-1.5 flex items-center gap-2 flex-wrap">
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
              {canSwitchType && (
                <div className="mt-2.5">
                  <label
                    htmlFor="dataset-type-override"
                    className="block text-[10px] font-semibold uppercase text-ink-subtle mb-1"
                  >
                    {concreteDetectedType ? 'Override Type' : 'Select Pipeline Type'}
                  </label>
                  <select
                    id="dataset-type-override"
                    aria-label="Dataset Type"
                    value={selectedType}
                    onChange={(e) => setSelectedType(e.target.value)}
                    className="h-8 w-full rounded-lg border border-sky-200 bg-white px-2.5 text-xs font-semibold text-[#101828] capitalize focus:border-brand-400 focus:outline-none"
                  >
                    {!selectedType && <option value="">Choose supported type...</option>}
                    {supported
                      .filter((typeKey) => Boolean(PIPELINE_CATALOG[typeKey]))
                      .map((typeKey) => (
                        <option key={typeKey} value={typeKey} className="capitalize">
                          {typeKey.toUpperCase()}
                        </option>
                      ))}
                  </select>
                </div>
              )}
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
                {classification.signals?.audio_count !== undefined &&
                classification.signals?.image_count !== undefined
                  ? `Audio: ${classification.signals.audio_count} • Images: ${classification.signals.image_count}`
                  : classification.signals?.audio_count !== undefined
                  ? `Audio Files: ${classification.signals.audio_count}`
                  : classification.signals?.image_count !== undefined
                  ? `Images: ${classification.signals.image_count}`
                  : `Columns: ${availableCols.length}`}
              </p>
              <p className="mt-0.5 text-[11px] text-ink-muted">
                {classification.signals?.audio_count !== undefined
                  ? `Formats: ${(classification.signals?.formats || []).join(', ') || 'Audio'} • Meta Cols: ${availableCols.length}`
                  : classification.signals?.image_count !== undefined
                  ? `Formats: ${(classification.signals?.formats || []).join(', ') || 'Image'} • Meta Cols: ${availableCols.length}`
                  : `Numeric: ${classification.signals?.numeric_like_columns?.length ?? 0} • Free-Text: ${classification.signals?.free_text_columns?.length ?? 0}`}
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

        {/* Active Pipeline Card (renders only the detected / selected pipeline) */}
        {activePipeline ? (
          (() => {
            const Icon = activePipeline.icon;
            return (
              <div
                data-testid={`pipeline-card-${activePipeline.key}`}
                className="rounded-2xl border border-[#101828] bg-white p-6 shadow-sky-glow ring-2 ring-brand-400/35"
              >
                <div className="flex items-start justify-between gap-3 flex-wrap">
                  <div className="flex items-center gap-3">
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#101828] text-brand-400 shrink-0">
                      <Icon className="h-5 w-5" />
                    </div>
                    <div>
                      <h2 className="text-sm font-bold text-[#101828]">{activePipeline.title}</h2>
                      <p className="text-xs text-ink-muted">{activePipeline.desc}</p>
                    </div>
                  </div>
                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                    <CheckCircle2 className="h-3.5 w-3.5" />
                    {selectedType && concreteDetectedType && selectedType !== concreteDetectedType
                      ? 'Manual Selection'
                      : 'Detected Pipeline'}
                  </span>
                </div>

                <div className="mt-4 space-y-1.5 border-t border-sky-100 pt-3">
                  <p className="text-[11px] font-semibold uppercase text-ink-subtle flex items-center gap-1.5">
                    <Bot className="h-3.5 w-3.5 text-sky-600" />
                    Agents That Will Execute
                  </p>
                  <div className="flex flex-wrap gap-1.5">
                    {activeAgents.map((ag) => (
                      <span
                        key={ag}
                        className="rounded-md border border-sky-100 bg-[#F7FBFF] px-2 py-0.5 text-[11px] font-medium text-[#101828]"
                      >
                        {ag}
                      </span>
                    ))}
                  </div>
                </div>
              </div>
            );
          })()
        ) : (
          <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-6 text-xs text-amber-900">
            Select a supported pipeline type in the <strong>Detected Type</strong> card above to inspect the agents that will execute.
          </div>
        )}

        {/* Column Selection for Conversational Datasets */}
        {selectedType === 'conversational' && availableCols.length > 0 && (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
            <h2 className="text-sm font-bold text-[#101828]">
              Configure Conversational Schema Mapping
            </h2>
            <p className="mt-0.5 text-xs text-ink-muted">
              Map conversation ID, turn number, speaker role, message content, and timestamp columns.
            </p>
            <div className="mt-4 grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
              {[
                { label: 'Conversation ID', val: selectedConversationColumn, set: setSelectedConversationColumn, optional: true },
                { label: 'Turn Number', val: selectedTurnColumn, set: setSelectedTurnColumn, optional: true },
                { label: 'Speaker Role', val: selectedSpeakerColumn, set: setSelectedSpeakerColumn, optional: true },
                { label: 'Message Column', val: selectedTextColumn, set: setSelectedTextColumn, optional: false },
                { label: 'Timestamp', val: selectedTimestampColumn, set: setSelectedTimestampColumn, optional: true },
              ].map((colCfg) => (
                <div key={colCfg.label}>
                  <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                    {colCfg.label}
                  </label>
                  <select
                    value={colCfg.val}
                    onChange={(e) => colCfg.set(e.target.value)}
                    className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                  >
                    {colCfg.optional && <option value="">None / Auto</option>}
                    {availableCols.map((col) => (
                      <option key={col} value={col}>
                        {col}
                      </option>
                    ))}
                  </select>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Column Selection for Text, Audio + Metadata, or Multimodal Selection */}
        {(selectedType === 'text' ||
          selectedType === 'multimodal' ||
          (selectedType === 'audio' && availableCols.length > 0)) &&
          availableCols.length > 0 &&
          classification.file_type !== 'txt' && (
            <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card">
              <h2 className="text-sm font-bold text-[#101828]">
                {selectedType === 'audio'
                  ? 'Select Audio Reference Column'
                  : selectedType === 'multimodal' &&
                    (classification.signals?.audio_count !== undefined || selectedAudioColumn) &&
                    !selectedImageColumn
                  ? 'Select Audio Path, Optional Transcript & Label Columns'
                  : selectedType === 'multimodal'
                  ? 'Select Image Path, Optional Text & Label Columns'
                  : 'Select Primary Text Column & Optional Label Column'}
              </h2>
              <p className="mt-0.5 text-xs text-ink-muted">
                Choose which fields hold the media path references, text/transcript records, or category labels.
              </p>
              <div className={`mt-4 grid grid-cols-1 gap-4 ${selectedType === 'multimodal' ? 'sm:grid-cols-3' : 'sm:grid-cols-2'}`}>
                {(selectedType === 'audio' ||
                  (selectedType === 'multimodal' &&
                    (classification.signals?.audio_count !== undefined || selectedAudioColumn) &&
                    !selectedImageColumn)) && (
                  <div>
                    <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                      Audio Reference Column
                    </label>
                    <select
                      value={selectedAudioColumn}
                      onChange={(e) => setSelectedAudioColumn(e.target.value)}
                      className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                    >
                      {availableCols.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
                {selectedType === 'multimodal' &&
                  !(
                    (classification.signals?.audio_count !== undefined || selectedAudioColumn) &&
                    !selectedImageColumn
                  ) && (
                  <div>
                    <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                      Image Reference Column
                    </label>
                    <select
                      value={selectedImageColumn}
                      onChange={(e) => setSelectedImageColumn(e.target.value)}
                      className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                    >
                      {availableCols.map((col) => (
                        <option key={col} value={col}>
                          {col}
                        </option>
                      ))}
                    </select>
                  </div>
                )}
                {selectedType !== 'audio' && (
                  <div>
                    <label className="mb-1.5 block text-xs font-semibold text-[#101828]">
                      {selectedType === 'multimodal' ? 'Optional Text Column' : 'Primary Text Column'}
                    </label>
                    <select
                      value={selectedTextColumn}
                      onChange={(e) => setSelectedTextColumn(e.target.value)}
                      className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm text-[#101828] focus:border-brand-400 focus:outline-none"
                    >
                      {selectedType === 'multimodal' && <option value="">None (no text column)</option>}
                      {availableCols
                        .filter((col) => col !== selectedImageColumn && col !== selectedAudioColumn)
                        .map((col) => (
                          <option key={col} value={col}>
                            {col}
                          </option>
                        ))}
                    </select>
                  </div>
                )}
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
                      .filter(
                        (col) =>
                          col !== selectedTextColumn &&
                          col !== selectedImageColumn &&
                          col !== selectedAudioColumn
                      )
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
