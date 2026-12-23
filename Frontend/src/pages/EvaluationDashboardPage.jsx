import React, { useCallback, useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  FlaskConical,
  Play,
  RefreshCw,
  UploadCloud,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition, SkeletonBlock } from '../components/common/MotionPrimitives';
import EvaluationResultsView from '../components/evaluation/EvaluationResultsView';
import {
  downloadEvaluationReport,
  listBenchmarks,
  listEvaluationHistory,
  runEvaluation,
  uploadBenchmark,
} from '../services/evaluationService';
import { getDatasetColumns, listDatasets } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatDateTime } from '../utils/formatters';

export default function EvaluationDashboardPage() {
  const toast = useToast();

  const [benchmarks, setBenchmarks] = useState([]);
  const [datasets, setDatasets] = useState([]);
  const [history, setHistory] = useState([]);
  const [selectedEvaluation, setSelectedEvaluation] = useState(null);
  const [activeSection, setActiveSection] = useState('detection');
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  // Benchmark upload form
  const [benchName, setBenchName] = useState('');
  const [benchDesc, setBenchDesc] = useState('');
  const [corruptedFile, setCorruptedFile] = useState(null);
  const [cleanFile, setCleanFile] = useState(null);
  const [annotationsJson, setAnnotationsJson] = useState('');
  const [uploadingBench, setUploadingBench] = useState(false);

  // Evaluation runner form
  const [sourceMode, setSourceMode] = useState('benchmark'); // 'benchmark' | 'dataset'
  const [selectedBenchmarkId, setSelectedBenchmarkId] = useState('');
  const [selectedDatasetId, setSelectedDatasetId] = useState('');
  const [availableCols, setAvailableCols] = useState([]);
  const [targetColumn, setTargetColumn] = useState('');
  const [taskType, setTaskType] = useState('auto');
  const [autoApplyMode, setAutoApplyMode] = useState('safe_auto');
  const [runningEval, setRunningEval] = useState(false);

  const loadWorkspace = useCallback(async () => {
    setLoading(true);
    setError('');
    try {
      const [benches, dsRes, hist] = await Promise.all([
        listBenchmarks(),
        listDatasets({ sort_by: 'created_at', sort_order: 'desc' }),
        listEvaluationHistory(),
      ]);
      setBenchmarks(benches || []);
      setDatasets(dsRes?.datasets || []);
      setHistory(hist || []);

      if (benches?.length > 0 && !selectedBenchmarkId) {
        setSelectedBenchmarkId(String(benches[0].id));
      }
      if (dsRes?.datasets?.length > 0 && !selectedDatasetId) {
        setSelectedDatasetId(String(dsRes.datasets[0].id));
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

  // Load dataset columns dynamically when selected benchmark or dataset changes
  useEffect(() => {
    let active = true;
    async function loadCols() {
      let dsIdToInspect = null;
      if (sourceMode === 'benchmark' && selectedBenchmarkId) {
        const b = benchmarks.find((item) => String(item.id) === String(selectedBenchmarkId));
        dsIdToInspect = b?.corrupted_dataset_id || null;
      } else if (sourceMode === 'dataset' && selectedDatasetId) {
        dsIdToInspect = Number(selectedDatasetId);
      }
      if (!dsIdToInspect) {
        setAvailableCols([]);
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
  }, [sourceMode, selectedBenchmarkId, selectedDatasetId, benchmarks]);

  const handleUploadBenchmark = async (e) => {
    e.preventDefault();
    if (!corruptedFile) {
      toast.error('Please select a corrupted CSV or XLSX file.');
      return;
    }
    setUploadingBench(true);
    try {
      const res = await uploadBenchmark({
        name: benchName,
        description: benchDesc,
        corruptedFile,
        cleanFile,
        annotationsJson,
      });
      toast.success(
        `${res.message} (${res.annotations_count} ground-truth annotation(s))`,
        'Benchmark Ready'
      );
      setBenchName('');
      setBenchDesc('');
      setCorruptedFile(null);
      setCleanFile(null);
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

  const handleRunEvaluation = async (e) => {
    e.preventDefault();
    if (runningEval) return;
    if (sourceMode === 'benchmark' && !selectedBenchmarkId) {
      toast.error('Select or upload a benchmark first.');
      return;
    }
    if (sourceMode === 'dataset' && !selectedDatasetId) {
      toast.error('Select an uploaded dataset first.');
      return;
    }

    setRunningEval(true);
    setError('');
    try {
      const payload = {
        benchmark_id: sourceMode === 'benchmark' ? Number(selectedBenchmarkId) : null,
        dataset_id: sourceMode === 'dataset' ? Number(selectedDatasetId) : null,
        auto_apply_mode: autoApplyMode,
        target_column: targetColumn || null,
        task_type: taskType,
      };
      const evalRun = await runEvaluation(payload);
      setSelectedEvaluation(evalRun);
      setHistory((prev) => [evalRun, ...prev.filter((item) => item.id !== evalRun.id)]);
      toast.success(`Evaluation #${evalRun.id} completed.`, 'Evaluation Finished');
    } catch (err) {
      const msg = extractApiError(err, 'Evaluation execution failed.');
      setError(msg);
      toast.error(msg);
    } finally {
      setRunningEval(false);
    }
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
              5-Parameter Autonomous Evaluation Engine
            </div>
            <h1 className="mt-2 text-2xl font-bold tracking-tight text-[#101828]">
              DataGuard AI Evaluation Dashboard
            </h1>
            <p className="mt-1 text-xs text-ink-muted">
              Measure Error Detection (Precision/Recall/F1), Correction Accuracy, Valid Data
              Preservation, Processing Efficiency, and Downstream ML Impact on identical splits.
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
              Upload a corrupted dataset and an optional clean reference dataset (or JSON
              annotations) to derive verified ground-truth labels.
            </p>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Benchmark Name</span>
                <input
                  type="text"
                  value={benchName}
                  onChange={(e) => setBenchName(e.target.value)}
                  placeholder="e.g. Customer Churn Benchmark"
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs text-[#101828]"
                />
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Notes (Optional)</span>
                <input
                  type="text"
                  value={benchDesc}
                  onChange={(e) => setBenchDesc(e.target.value)}
                  placeholder="e.g. 10% missing, 5 duplicates"
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs text-[#101828]"
                />
              </label>
            </div>

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <label className="block text-xs">
                <span className="font-semibold text-[#101828]">Corrupted Dataset *</span>
                <input
                  type="file"
                  accept=".csv,.xlsx"
                  onChange={(e) => setCorruptedFile(e.target.files?.[0] || null)}
                  className="mt-1 block w-full text-xs text-ink-muted file:mr-3 file:rounded-lg file:border-0 file:bg-[#EAF6FF] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-sky-800"
                />
              </label>
              <label className="block text-xs">
                <span className="font-semibold text-[#101828]">Clean Reference Dataset</span>
                <input
                  type="file"
                  accept=".csv,.xlsx"
                  onChange={(e) => setCleanFile(e.target.files?.[0] || null)}
                  className="mt-1 block w-full text-xs text-ink-muted file:mr-3 file:rounded-lg file:border-0 file:bg-emerald-50 file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-emerald-800"
                />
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

            <div className="flex gap-2">
              {[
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

            {sourceMode === 'benchmark' ? (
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
                      {b.name} ({b.total_rows}x{b.total_columns})
                      {b.has_ground_truth ? ` · ${b.annotation_summary?.total || 0} GT errors` : ' · No GT'}
                    </option>
                  ))}
                </select>
              </label>
            ) : (
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Select Dataset</span>
                <select
                  value={selectedDatasetId}
                  onChange={(e) => setSelectedDatasetId(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="">-- Choose a dataset --</option>
                  {datasets.map((d) => (
                    <option key={d.id} value={d.id}>
                      {d.filename} ({d.total_rows}x{d.total_columns})
                    </option>
                  ))}
                </select>
              </label>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">ML Target Column (Optional)</span>
                <select
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 font-mono text-xs text-[#101828]"
                >
                  <option value="">Skip ML evaluation</option>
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
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="auto">Auto-detect</option>
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </label>

              <label className="block text-xs">
                <span className="font-semibold text-ink-muted">Correction Mode</span>
                <select
                  value={autoApplyMode}
                  onChange={(e) => setAutoApplyMode(e.target.value)}
                  className="mt-1 w-full rounded-xl border border-sky-200 bg-[#F9FCFF] px-3 py-2 text-xs font-semibold text-[#101828]"
                >
                  <option value="safe_auto">Auto-apply Safe Fixes</option>
                  <option value="none">Detection Only (No Apply)</option>
                </select>
              </label>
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

        {/* Loading or Active Evaluation Results */}
        {loading ? (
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
