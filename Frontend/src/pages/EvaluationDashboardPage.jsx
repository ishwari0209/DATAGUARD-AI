import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FlaskConical,
  Layers,
  Play,
  RefreshCw,
  UploadCloud,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition, SkeletonBlock } from '../components/common/MotionPrimitives';
import EvaluationProgressTracker from '../components/evaluation/EvaluationProgressTracker';
import EvaluationResultsView from '../components/evaluation/EvaluationResultsView';
import {
  downloadEvaluationReport,
  getEvaluationRun,
  getEvaluationStatus,
  listBenchmarks,
  listCompletedRuns,
  listEvaluationHistory,
  runEvaluation,
  uploadBenchmark,
} from '../services/evaluationService';
import { getDatasetColumns, listDatasets, listUnifiedDatasets } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatDateTime } from '../utils/formatters';

const BENCHMARK_ACCEPT_TYPES =
  '.csv,.xlsx,.xls,.txt,.json,.jsonl,.zip,.png,.jpg,.jpeg,.webp,.bmp,.tiff,.tif,.gif,.wav,.mp3,.flac,.ogg,.m4a,.aac,.wma,.aiff,.opus';

const PIPELINE_PREVIEW_MAP = {
  tabular: {
    name: 'Tabular Quality Detection Pipeline',
    agents: [
      'Missing Value Agent',
      'Duplicate Detection Agent',
      'Invalid Value Agent',
      'Anomaly Detection Agent',
      'Data Correction Agent',
      'Supervisor Agent',
    ],
  },
  text: {
    name: 'Text Quality Detection Pipeline',
    agents: [
      'Missing Text Agent',
      'Duplicate Text Agent',
      'Text Noise Agent',
      'Spelling & Grammar Agent',
      'Text Structure & Label Agent',
      'Text Correction Agent',
    ],
  },
  conversational: {
    name: 'Conversational Quality Detection Pipeline',
    agents: [
      'Missing Text Agent',
      'Duplicate Text Agent',
      'Text Noise Agent',
      'Spelling & Grammar Agent',
      'Conversation Structure Agent',
      'Conversation Consistency Agent',
      'Conversational Supervisor Agent',
    ],
  },
  image: {
    name: 'Image Quality Detection Pipeline',
    agents: [
      'Missing Image Agent',
      'Duplicate Image Agent',
      'Image Quality Agent',
      'Image Format Agent',
      'Image Label Agent',
      'Image Correction Agent',
    ],
  },
  audio: {
    name: 'Audio Quality Detection Pipeline',
    agents: [
      'Audio Integrity Agent',
      'Audio Duplicate Agent',
      'Audio Signal Quality Agent',
      'Audio Metadata Agent',
      'Audio Correction Agent',
    ],
  },
  multimodal: {
    name: 'Multimodal Quality Detection Pipeline',
    agents: [
      'Multimodal Supervisor',
      'Image / Audio Specialized Agents',
      'Duplicate Text Agent',
      'Tabular Metadata Agents',
    ],
  },
};

export default function EvaluationDashboardPage() {
  const toast = useToast();
  const pollTimerRef = useRef(null);

  const [benchmarks, setBenchmarks] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [completedRuns, setCompletedRuns] = useState([]);
  const [history, setHistory] = useState([]);
  const [selectedEvaluation, setSelectedEvaluation] = useState(null);
  const [liveStatus, setLiveStatus] = useState(null);
  const [lastRunPayload, setLastRunPayload] = useState(null);
  const [activeSection, setActiveSection] = useState('detection');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Benchmark upload form
  const [benchName, setBenchName] = useState('');
  const [benchDesc, setBenchDesc] = useState('');
  const [datasetTypeHint, setDatasetTypeHint] = useState('');
  const [corruptedFile, setCorruptedFile] = useState(null);
  const [cleanFile, setCleanFile] = useState(null);
  const [cleanedFile, setCleanedFile] = useState(null);
  const [annotationsJson, setAnnotationsJson] = useState('');
  const [uploadingBench, setUploadingBench] = useState(false);

  // Evaluation runner form
  const [sourceMode, setSourceMode] = useState('benchmark'); // 'benchmark' | 'completed_run' | 'dataset'
  const [selectedBenchmarkId, setSelectedBenchmarkId] = useState('');
  const [selectedDatasetUid, setSelectedDatasetUid] = useState('');
  const [selectedCompletedRunUid, setSelectedCompletedRunUid] = useState('');
  const [selectedCleanedExportId, setSelectedCleanedExportId] = useState('');
  const [selectedRefBenchmarkId, setSelectedRefBenchmarkId] = useState('');
  const [availableCols, setAvailableCols] = useState([]);
  const [targetColumn, setTargetColumn] = useState('');
  const [taskType, setTaskType] = useState('auto');
  const [autoApplyMode, setAutoApplyMode] = useState('safe_auto');
  const [runningEval, setRunningEval] = useState(false);

  const stopPolling = useCallback(() => {
    if (pollTimerRef.current) {
      clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
  }, []);

  useEffect(() => () => stopPolling(), [stopPolling]);

  const loadWorkspace = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [benches, unifiedRes, hist, compRuns] = await Promise.all([
        listBenchmarks(),
        listUnifiedDatasets({ sort_by: 'created_at', sort_order: 'desc' }).catch(async () => {
          const fallback = await listDatasets({ sort_by: 'created_at', sort_order: 'desc' });
          return {
            datasets: (fallback?.datasets || []).map((d) => ({
              uid: `tabular:${d.id}`,
              id: d.id,
              dataset_type: 'tabular',
              filename: d.filename,
              record_count: d.total_rows,
              column_count: d.total_columns,
            })),
          };
        }),
        listEvaluationHistory(),
        listCompletedRuns().catch(() => []),
      ]);
      const unifiedList = unifiedRes?.datasets || [];
      const runsList = compRuns || [];
      setBenchmarks(benches || []);
      setDatasets(unifiedList);
      setCompletedRuns(runsList);
      setHistory(hist || []);

      if (benches?.length > 0 && !selectedBenchmarkId) {
        setSelectedBenchmarkId(String(benches[0].id));
      }
      if (runsList.length > 0 && !selectedCompletedRunUid) {
        setSelectedCompletedRunUid(runsList[0].uid);
        const firstExp = (runsList[0].cleaned_exports || [])[0];
        setSelectedCleanedExportId(firstExp ? String(firstExp.id) : '');
      }
      if (unifiedList.length > 0 && !selectedDatasetUid) {
        setSelectedDatasetUid(unifiedList[0].uid || `${unifiedList[0].dataset_type || 'tabular'}:${unifiedList[0].id}`);
      }
      if (hist?.length > 0 && !selectedEvaluation) {
        setSelectedEvaluation(hist[0]);
      }
    } catch (err) {
      setError(extractApiError(err, 'Unable to load Evaluation Engine workspace.'));
    } finally {
      setLoading(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    loadWorkspace();
  }, [loadWorkspace]);

  const activeBenchmark = useMemo(
    () => benchmarks.find((item) => String(item.id) === String(selectedBenchmarkId)) || null,
    [benchmarks, selectedBenchmarkId]
  );

  const activeUnifiedDataset = useMemo(
    () =>
      datasets.find(
        (d) =>
          (d.uid || `${d.dataset_type || 'tabular'}:${d.id}`) === String(selectedDatasetUid)
      ) || null,
    [datasets, selectedDatasetUid]
  );

  const activeCompletedRun = useMemo(
    () => completedRuns.find((r) => String(r.uid) === String(selectedCompletedRunUid)) || null,
    [completedRuns, selectedCompletedRunUid]
  );

  const compatibleRefBenchmarks = useMemo(() => {
    if (!activeCompletedRun) return benchmarks;
    return benchmarks.filter((b) => (b.dataset_type || 'tabular') === activeCompletedRun.dataset_type);
  }, [activeCompletedRun, benchmarks]);

  const detectedSelectionType =
    sourceMode === 'benchmark'
      ? activeBenchmark?.dataset_type || 'tabular'
      : sourceMode === 'completed_run'
        ? activeCompletedRun?.dataset_type || 'tabular'
        : activeUnifiedDataset?.dataset_type || 'tabular';

  const pipelinePreview =
    PIPELINE_PREVIEW_MAP[detectedSelectionType] || PIPELINE_PREVIEW_MAP.tabular;

  // Load dataset columns dynamically when selected benchmark or dataset changes
  useEffect(() => {
    let active = true;
    async function loadCols() {
      let dsIdToInspect = null;
      if (sourceMode === 'benchmark' && activeBenchmark?.dataset_type === 'tabular') {
        dsIdToInspect = activeBenchmark.corrupted_dataset_id || null;
      } else if (sourceMode === 'completed_run' && activeCompletedRun?.dataset_type === 'tabular') {
        dsIdToInspect = Number(activeCompletedRun.dataset_id);
      } else if (sourceMode === 'dataset' && activeUnifiedDataset?.dataset_type === 'tabular') {
        dsIdToInspect = Number(activeUnifiedDataset.id);
      }
      if (!dsIdToInspect) {
        setAvailableCols([]);
        setTargetColumn('');
        return;
      }
      try {
        const res = await getDatasetColumns(dsIdToInspect);
        if (!active) return;
        setAvailableCols(res?.columns || []);
      } catch {
        if (active) setAvailableCols([]);
      }
    }
    loadCols();
    return () => {
      active = false;
    };
  }, [sourceMode, activeBenchmark, activeUnifiedDataset]);

  const handleUploadBenchmark = async (e) => {
    e.preventDefault();
    if (!corruptedFile) {
      toast.error('Please select a corrupted benchmark file (CSV, XLSX, TXT, JSON, JSONL, Image, Audio, or ZIP).');
      return;
    }
    setUploadingBench(true);
    try {
      const res = await uploadBenchmark({
        name: benchName,
        description: benchDesc,
        corruptedFile,
        cleanFile,
        cleanedFile,
        annotationsJson,
        datasetTypeHint,
      });
      toast.success(
        `${res.message} [${String(res.benchmark?.dataset_type || 'tabular').toUpperCase()}] (${res.annotations_count} ground-truth annotation(s))`,
        'Benchmark Ready'
      );
      setBenchName('');
      setBenchDesc('');
      setDatasetTypeHint('');
      setCorruptedFile(null);
      setCleanFile(null);
      setCleanedFile(null);
      setAnnotationsJson('');
      const updated = await listBenchmarks();
      setBenchmarks(updated || []);
      if (res.benchmark?.id) {
        setSourceMode('benchmark');
        setSelectedBenchmarkId(String(res.benchmark.id));
      }
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to upload evaluation benchmark.'));
    } finally {
      setUploadingBench(false);
    }
  };

  const executeAndTrackEvaluation = useCallback(
    async (payload) => {
      stopPolling();
      setRunningEval(true);
      setError('');
      setLastRunPayload(payload);

      try {
        const evalRun = await runEvaluation({ ...payload, async_execution: true });
        if (evalRun.status === 'completed') {
          setLiveStatus(null);
          setSelectedEvaluation(evalRun);
          setHistory((prev) => [evalRun, ...prev.filter((item) => item.id !== evalRun.id)]);
          setRunningEval(false);
          toast.success(`Evaluation #${evalRun.id} completed.`, 'Evaluation Finished');
          return;
        }

        if (evalRun.status === 'failed') {
          setLiveStatus(evalRun);
          setRunningEval(false);
          setError(evalRun.error_message || 'Evaluation failed.');
          return;
        }

        // Poll real backend 8-stage + per-agent status API
        setLiveStatus(evalRun);
        pollTimerRef.current = setInterval(async () => {
          try {
            const st = await getEvaluationStatus(evalRun.id);
            setLiveStatus(st);
            if (st.status === 'completed') {
              stopPolling();
              const fullRun = await getEvaluationRun(evalRun.id);
              setLiveStatus(null);
              setSelectedEvaluation(fullRun);
              setHistory((prev) => [fullRun, ...prev.filter((item) => item.id !== fullRun.id)]);
              setRunningEval(false);
              toast.success(`Evaluation #${fullRun.id} completed.`, 'Evaluation Finished');
            } else if (st.status === 'failed') {
              stopPolling();
              setRunningEval(false);
              setError(st.error_message || 'Evaluation execution failed.');
              toast.error(st.error_message || 'Evaluation execution failed.');
            }
          } catch (pollErr) {
            stopPolling();
            setRunningEval(false);
            const msg = extractApiError(pollErr, 'Lost connection while polling evaluation status.');
            setError(msg);
          }
        }, 600);
      } catch (err) {
        stopPolling();
        setRunningEval(false);
        const msg = extractApiError(err, 'Evaluation execution failed.');
        setError(msg);
        toast.error(msg);
      }
    },
    [stopPolling, toast]
  );

  const handleRunEvaluation = async (e) => {
    e.preventDefault();
    if (runningEval) return;
    if (sourceMode === 'benchmark' && !selectedBenchmarkId) {
      toast.error('Select or upload a benchmark first.');
      return;
    }
    if (sourceMode === 'completed_run' && !activeCompletedRun) {
      toast.error('Select a completed pipeline analysis run first.');
      return;
    }
    if (sourceMode === 'dataset' && !activeUnifiedDataset) {
      toast.error('Select an uploaded dataset first.');
      return;
    }

    const payload =
      sourceMode === 'completed_run'
        ? {
            benchmark_id: selectedRefBenchmarkId ? Number(selectedRefBenchmarkId) : null,
            dataset_id: Number(activeCompletedRun.dataset_id),
            source_dataset_type: activeCompletedRun.dataset_type || 'tabular',
            analysis_run_id: Number(activeCompletedRun.analysis_run_id),
            cleaned_export_id: selectedCleanedExportId ? Number(selectedCleanedExportId) : null,
            auto_apply_mode: 'none',
            target_column: detectedSelectionType === 'tabular' ? targetColumn || null : null,
            task_type: taskType,
          }
        : {
            benchmark_id: sourceMode === 'benchmark' ? Number(selectedBenchmarkId) : null,
            dataset_id: sourceMode === 'dataset' ? Number(activeUnifiedDataset.id) : null,
            source_dataset_type: sourceMode === 'dataset' ? activeUnifiedDataset.dataset_type || 'tabular' : null,
            auto_apply_mode: autoApplyMode,
            target_column: detectedSelectionType === 'tabular' ? targetColumn || null : null,
            task_type: taskType,
          };
    await executeAndTrackEvaluation(payload);
  };

  const handleDownloadReport = async (evalId, format) => {
    try {
      await downloadEvaluationReport(evalId, format);
      toast.success(`Downloaded ${format.toUpperCase()} evaluation report.`);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to download evaluation report.'));
    }
  };

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        {/* Page Header */}
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <div className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-3 py-1 text-[11px] font-semibold text-sky-700">
              <FlaskConical className="h-3.5 w-3.5" />
              Unified 6-Modality Autonomous Evaluation Engine
            </div>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828]">
              DataGuard AI Evaluation Dashboard
            </h1>
            <p className="mt-1 text-xs text-ink-muted">
              Evaluate Tabular, Text, Conversational, Image, Audio &amp; Multimodal pipelines using
              real ground truth for Detection (P/R/F1), Correction Accuracy, Preservation, Efficiency &amp; ML impact.
            </p>
          </div>
          <button
            type="button"
            onClick={loadWorkspace}
            className="inline-flex items-center gap-1.5 self-start rounded-xl border border-sky-200 bg-white px-3.5 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
          >
            <RefreshCw className="h-3.5 w-3.5 text-sky-600" />
            Refresh Workspace
          </button>
        </div>

        {error && (
          <div className="flex items-start gap-2.5 rounded-2xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-800">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Top Setup Grid: Benchmark Upload + Run Evaluation */}
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          {/* Upload Benchmark Form */}
          <form
            onSubmit={handleUploadBenchmark}
            className="space-y-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6"
          >
            <div className="flex items-center gap-2">
              <UploadCloud className="h-4 w-4 text-sky-600" />
              <h2 className="text-sm font-bold text-[#101828]">
                1. Upload Ground-Truth Benchmark
              </h2>
            </div>
            <p className="text-xs text-ink-muted">
              Upload a corrupted dataset across all 6 modalities (CSV, XLSX, TXT, JSON, JSONL,
              Images, Audio, or ZIP) plus an optional clean reference dataset or JSON annotations.
            </p>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Benchmark Name</span>
                <input
                  type="text"
                  value={benchName}
                  onChange={(e) => setBenchName(e.target.value)}
                  placeholder="e.g. Multimodal Product Benchmark"
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs text-[#101828]"
                />
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Dataset Type</span>
                <select
                  aria-label="Benchmark Dataset Type Hint"
                  value={datasetTypeHint}
                  onChange={(e) => setDatasetTypeHint(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="">Auto-detect</option>
                  <option value="tabular">Tabular</option>
                  <option value="text">Text</option>
                  <option value="conversational">Conversational</option>
                  <option value="image">Image</option>
                  <option value="audio">Audio</option>
                  <option value="multimodal">Multimodal</option>
                </select>
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Notes (Optional)</span>
                <input
                  type="text"
                  value={benchDesc}
                  onChange={(e) => setBenchDesc(e.target.value)}
                  placeholder="e.g. HTML noise & corrupt assets"
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs text-[#101828]"
                />
              </label>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block text-xs">
                <span className="font-semibold text-[#101828]">Corrupted Dataset *</span>
                <input
                  type="file"
                  accept={BENCHMARK_ACCEPT_TYPES}
                  onChange={(e) => setCorruptedFile(e.target.files?.[0] || null)}
                  className="mt-1 block w-full text-xs text-ink-muted file:mr-3 file:rounded-lg file:border-0 file:bg-[#EAF6FF] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-sky-800"
                />
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-[#101828]">Clean Reference Dataset</span>
                <input
                  type="file"
                  accept={BENCHMARK_ACCEPT_TYPES}
                  onChange={(e) => setCleanFile(e.target.files?.[0] || null)}
                  className="mt-1 block w-full text-xs text-ink-muted file:mr-3 file:rounded-lg file:border-0 file:bg-emerald-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-emerald-800"
                />
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-[#101828]">
                  AI-Cleaned Output Dataset <span className="font-normal text-ink-subtle">(Optional)</span>
                </span>
                <input
                  type="file"
                  aria-label="AI-Cleaned Output Dataset"
                  accept={BENCHMARK_ACCEPT_TYPES}
                  onChange={(e) => setCleanedFile(e.target.files?.[0] || null)}
                  className="mt-1 block w-full text-xs text-ink-muted file:mr-3 file:rounded-lg file:border-0 file:bg-violet-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-violet-800"
                />
                <span className="mt-1 block text-[10px] text-ink-subtle">
                  Evaluates your cleaned file directly against Clean Reference without rerunning cleaning.
                </span>
              </label>
            </div>

            <label className="block text-xs">
              <span className="font-semibold text-ink-muted">
                Explicit Ground-Truth Annotations JSON (Optional)
              </span>
              <textarea
                rows={2}
                value={annotationsJson}
                onChange={(e) => setAnnotationsJson(e.target.value)}
                placeholder='[{"error_type":"missing_value","row_number":3,"column_name":"age","expected_value":"29"}]'
                className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 font-mono text-[11px] text-[#101828]"
              />
            </label>

            <button
              type="submit"
              disabled={uploadingBench}
              className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-60"
            >
              <UploadCloud className="h-3.5 w-3.5 text-brand-400" />
              {uploadingBench ? 'Uploading Benchmark...' : 'Upload Benchmark'}
            </button>
          </form>

          {/* Run Evaluation Form */}
          <form
            onSubmit={handleRunEvaluation}
            className="space-y-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card lg:col-span-6"
          >
            <div className="flex items-center gap-2">
              <Play className="h-4 w-4 text-emerald-600" />
              <h2 className="text-sm font-bold text-[#101828]">2. Run Evaluation</h2>
            </div>

            <div className="flex flex-wrap gap-2">
              {[
                { key: 'completed_run', label: `Completed Pipeline Run (${completedRuns.length})` },
                { key: 'benchmark', label: `Ground-Truth Benchmark (${benchmarks.length})` },
                { key: 'dataset', label: `Uploaded Dataset (${datasets.length})` },
              ].map((m) => (
                <button
                  key={m.key}
                  type="button"
                  onClick={() => setSourceMode(m.key)}
                  className={`rounded-xl px-3 py-1.5 text-xs font-semibold ${
                    sourceMode === m.key
                      ? 'bg-[#101828] text-white'
                      : 'bg-[#F4FAFF] text-ink-muted hover:bg-[#EAF6FF]'
                  }`}
                >
                  {m.label}
                </button>
              ))}
            </div>

            {sourceMode === 'completed_run' ? (
              <div className="space-y-3">
                <label className="block text-xs">
                  <span className="font-semibold text-ink-muted">Select Completed Analysis Run</span>
                  <select
                    aria-label="Select Completed Analysis Run"
                    value={selectedCompletedRunUid}
                    onChange={(e) => {
                      const nextUid = e.target.value;
                      setSelectedCompletedRunUid(nextUid);
                      const found = completedRuns.find((r) => String(r.uid) === String(nextUid));
                      const firstExp = found?.cleaned_exports?.[0];
                      setSelectedCleanedExportId(firstExp ? String(firstExp.id) : '');
                      setSelectedRefBenchmarkId('');
                    }}
                    className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                  >
                    <option value="">-- Choose completed run --</option>
                    {completedRuns.map((r) => (
                      <option key={r.uid} value={r.uid}>
                        [{String(r.dataset_type || 'tabular').toUpperCase()}] {r.dataset_name} &mdash; Run #{r.analysis_run_id} ({r.total_issues} issues)
                      </option>
                    ))}
                  </select>
                </label>

                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <label className="block text-xs">
                    <span className="font-semibold text-ink-muted">Actual Cleaned Export</span>
                    <select
                      aria-label="Select Cleaned Export"
                      value={selectedCleanedExportId}
                      onChange={(e) => setSelectedCleanedExportId(e.target.value)}
                      className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                    >
                      <option value="">None (Evaluate uncleaned / latest)</option>
                      {(activeCompletedRun?.cleaned_exports || []).map((ex) => (
                        <option key={ex.id} value={ex.id}>
                          Export #{ex.id}: {ex.filename} ({ex.applied_corrections_count} applied)
                        </option>
                      ))}
                    </select>
                  </label>

                  <label className="block text-xs">
                    <span className="font-semibold text-ink-muted">Clean Reference Benchmark (Optional)</span>
                    <select
                      aria-label="Select Clean Reference Benchmark"
                      value={selectedRefBenchmarkId}
                      onChange={(e) => setSelectedRefBenchmarkId(e.target.value)}
                      className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                    >
                      <option value="">None (Preservation &amp; Efficiency only)</option>
                      {compatibleRefBenchmarks.map((b) => (
                        <option key={b.id} value={b.id}>
                          [{String(b.dataset_type || 'tabular').toUpperCase()}] {b.name}
                        </option>
                      ))}
                    </select>
                  </label>
                </div>
                <p className="rounded-xl border border-emerald-200/80 bg-emerald-50/70 px-3 py-2 text-[11px] text-emerald-900">
                  Read-only evaluation: uses persisted detection findings, applied correction history, and the selected Cleaned Export without re-running agents or mutating datasets.
                </p>
              </div>
            ) : sourceMode === 'benchmark' ? (
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Select Benchmark</span>
                <select
                  value={selectedBenchmarkId}
                  onChange={(e) => setSelectedBenchmarkId(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="">-- Choose a benchmark --</option>
                  {benchmarks.map((b) => (
                    <option key={b.id} value={b.id}>
                      [{String(b.dataset_type || 'tabular').toUpperCase()}] {b.name} ({b.total_rows}x{b.total_columns})
                      {b.has_ground_truth
                        ? ` · ${b.annotation_summary?.total || 0} GT (${b.annotation_source || 'verified'})`
                        : ' · No GT'}
                      {b.cleaned_filename ? ` · AI-Cleaned: ${b.cleaned_filename}` : ''}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Select Unified Dataset (All 6 Modalities)</span>
                <select
                  aria-label="Select Unified Dataset"
                  value={selectedDatasetUid}
                  onChange={(e) => setSelectedDatasetUid(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="">-- Choose a dataset --</option>
                  {datasets.map((d) => {
                    const dtype = d.dataset_type || 'tabular';
                    const uid = d.uid || `${dtype}:${d.id}`;
                    return (
                      <option key={uid} value={uid}>
                        [{String(dtype).toUpperCase()}] {d.filename} ({d.record_count ?? d.total_rows ?? 0}x
                        {d.column_count ?? d.total_columns ?? 1})
                      </option>
                    );
                  })}
                </select>
              </label>
            )}

            {/* Detected Dataset Type & Pipeline Preview */}
            {(activeBenchmark || activeUnifiedDataset || activeCompletedRun) && (
              <div
                data-testid="selected-pipeline-preview"
                className="rounded-xl border border-sky-100 bg-[#F4FAFF] p-3 text-xs"
              >
                <div className="flex flex-wrap items-center gap-2">
                  <span className="inline-flex items-center gap-1 rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-bold uppercase text-indigo-800 ring-1 ring-indigo-200">
                    <Layers className="h-3 w-3" />
                    Detected Type: {detectedSelectionType}
                  </span>
                  {sourceMode === 'benchmark' &&
                    (activeBenchmark?.detected_modalities || []).length > 1 && (
                      <span className="rounded-full bg-sky-100 px-2 py-0.5 text-[11px] font-semibold text-sky-800">
                        Modalities: {activeBenchmark.detected_modalities.join(' + ')}
                      </span>
                    )}
                  <span className="font-semibold text-[#101828]">{pipelinePreview.name}</span>
                </div>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  {pipelinePreview.agents.map((ag) => (
                    <span
                      key={ag}
                      className="rounded-md bg-white px-2 py-0.5 text-[10px] font-medium text-ink-muted ring-1 ring-sky-200/70"
                    >
                      {ag}
                    </span>
                  ))}
                </div>
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">ML Target Column (Tabular Only)</span>
                <select
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  disabled={detectedSelectionType !== 'tabular'}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 font-mono text-xs text-[#101828] disabled:opacity-50"
                >
                  <option value="">
                    {detectedSelectionType === 'tabular'
                      ? 'Skip ML evaluation'
                      : `N/A for ${detectedSelectionType}`}
                  </option>
                  {availableCols.map((c) => (
                    <option key={c.name} value={c.name}>
                      {c.name} ({c.semantic_type})
                    </option>
                  ))}
                </select>
              </label>

              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">ML Task Type</span>
                <select
                  value={taskType}
                  onChange={(e) => setTaskType(e.target.value)}
                  disabled={detectedSelectionType !== 'tabular'}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] disabled:opacity-50"
                >
                  <option value="auto">Auto-detect</option>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </label>

              {(() => {
                const selectedBenchObj =
                  sourceMode === 'benchmark'
                    ? benchmarks.find((b) => String(b.id) === String(selectedBenchmarkId))
                    : null;
                const usesUploadedCleaned = Boolean(selectedBenchObj?.cleaned_filename);
                return (
                  <label className="block text-xs">
                    <span className="font-semibold text-ink-muted">Correction Mode</span>
                    <select
                      value={
                        sourceMode === 'completed_run' || usesUploadedCleaned
                          ? 'none'
                          : autoApplyMode
                      }
                      onChange={(e) => setAutoApplyMode(e.target.value)}
                      disabled={sourceMode === 'completed_run' || usesUploadedCleaned}
                      className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828] disabled:opacity-50"
                    >
                      <option value="safe_auto">
                        {sourceMode === 'completed_run'
                          ? 'Read-only (Use Existing Export)'
                          : 'Auto-apply Safe Fixes'}
                      </option>
                      <option value="none">
                        {usesUploadedCleaned
                          ? 'Uploaded AI-Cleaned Output (No Rerun)'
                          : 'Detection Only (No Apply)'}
                      </option>
                    </select>
                  </label>
                );
              })()}
            </div>

            <button
              type="submit"
              disabled={runningEval}
              className="inline-flex items-center gap-2 rounded-xl bg-emerald-600 px-4 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-60"
            >
              <Play className="h-3.5 w-3.5" />
              {runningEval ? 'Running 5-Parameter Evaluation...' : 'Run Evaluation'}
            </button>
          </form>
        </div>

        {/* Real-Time Progress, Loading, or Active Evaluation Results */}
        {liveStatus ? (
          <EvaluationProgressTracker
            statusData={liveStatus}
            retrying={runningEval}
            onRetry={lastRunPayload ? () => executeAndTrackEvaluation(lastRunPayload) : undefined}
          />
        ) : loading ? (
          <div className="space-y-4 rounded-2xl border border-sky-200/80 bg-white p-6">
            <SkeletonBlock className="h-6 w-64" />
            <SkeletonBlock className="h-32 w-full" />
          </div>
        ) : selectedEvaluation ? (
          <EvaluationResultsView
            evaluation={selectedEvaluation}
            activeSection={activeSection}
            onSectionChange={setActiveSection}
            onDownloadReport={handleDownloadReport}
          />
        ) : (
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-10 text-center shadow-card">
            <CheckCircle2 className="mx-auto h-9 w-9 text-sky-500" />
            <h3 className="mt-3 text-sm font-bold text-[#101828]">No Evaluations Run Yet</h3>
            <p className="mt-1 text-xs text-ink-muted">
              Upload a benchmark dataset or select an existing dataset above and click{' '}
              <strong>Run Evaluation</strong>.
            </p>
          </div>
        )}

        {/* Evaluation History */}
        {history.length > 0 && (
          <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
            <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-4">
              <h3 className="text-sm font-bold text-[#101828]">
                Evaluation Run History ({history.length})
              </h3>
            </div>
            <div className="overflow-x-auto">
              <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                <thead className="bg-[#F5FAFF] text-ink-subtle">
                  <tr>
                    <th className="px-5 py-3 font-semibold">Run</th>
                    <th className="px-4 py-3 font-semibold">Type</th>
                    <th className="px-4 py-3 font-semibold">Dataset</th>
                    <th className="px-4 py-3 font-semibold">Ground Truth</th>
                    <th className="px-4 py-3 font-semibold">Detection F1</th>
                    <th className="px-4 py-3 font-semibold">Correction Acc.</th>
                    <th className="px-4 py-3 font-semibold">Preservation</th>
                    <th className="px-4 py-3 font-semibold">Time</th>
                    <th className="px-5 py-3 text-right font-semibold">View</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-100">
                  {history.map((item) => {
                    const f1 = item.detection_metrics?.overall?.f1_score;
                    const acc = item.correction_metrics?.correction_accuracy;
                    const presRate = item.preservation_metrics?.preservation_rate;
                    const ms = item.efficiency_metrics?.total_processing_time_ms;
                    return (
                      <tr
                        key={item.id}
                        className={selectedEvaluation?.id === item.id ? 'bg-[#F4FAFF]' : 'hover:bg-[#F8FBFF]'}
                      >
                        <td className="px-5 py-3 font-mono font-bold">#{item.id}</td>
                        <td className="px-4 py-3">
                          <span className="rounded-full bg-indigo-50 px-2 py-0.5 text-[10px] font-bold uppercase text-indigo-800">
                            {item.dataset_type || 'tabular'}
                          </span>
                        </td>
                        <td className="px-4 py-3 font-semibold text-[#101828]">
                          {item.dataset_name} ({item.dataset_rows}x{item.dataset_columns})
                        </td>
                        <td className="px-4 py-3">{item.has_ground_truth ? 'Yes' : 'No'}</td>
                        <td className="px-4 py-3 font-mono">
                          {f1 != null ? `${(f1 * 100).toFixed(1)}%` : 'N/A'}
                        </td>
                        <td className="px-4 py-3 font-mono">{acc != null ? `${acc}%` : 'N/A'}</td>
                        <td className="px-4 py-3 font-mono">{presRate != null ? `${presRate}%` : 'N/A'}</td>
                        <td className="px-4 py-3 font-mono">{ms != null ? `${ms} ms` : 'N/A'}</td>
                        <td className="px-5 py-3 text-right">
                          <button
                            type="button"
                            onClick={() => setSelectedEvaluation(item)}
                            className="font-semibold text-sky-700 hover:text-sky-900"
                          >
                            Inspect
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </PageTransition>
    </DashboardLayout>
  );
}
