import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Link, useNavigate, useParams, useSearchParams } from 'react-router-dom';
import {
  AlertCircle,
  ArrowLeft,
  Bot,
  Play,
  RefreshCw,
  Sparkles,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import AnalysisProgressScreen from '../components/analysis/AnalysisProgressScreen';
import QualityScoreSection from '../components/analysis/QualityScoreSection';
import FindingsAndColumnsSection from '../components/analysis/FindingsAndColumnsSection';
import CorrectionsReviewPanel from '../components/analysis/CorrectionsReviewPanel';
import DuplicateReviewPanel from '../components/analysis/DuplicateReviewPanel';
import MissingValuesTabPanel from '../components/analysis/MissingValuesTabPanel';
import InvalidValuesTabPanel from '../components/analysis/InvalidValuesTabPanel';
import InconsistenciesTabPanel from '../components/analysis/InconsistenciesTabPanel';
import AnomaliesTabPanel from '../components/analysis/AnomaliesTabPanel';
import { PageTransition, SkeletonBlock } from '../components/common/MotionPrimitives';
import {
  applyAnomalyCorrection,
  applyApprovedCorrections,
  bulkAnomalyAction,
  bulkDecideSuggestions,
  changeMissingValueMethod,
  decideCorrectionSuggestion,
  downloadCleanedDataset,
  getAnalysisResults,
  getAnalysisStatus,
  listDatasetAnalyses,
  reanalyzeCleanedDataset,
  rescanAnomalies,
  rescanDuplicates,
  rescanInvalidValues,
  setAnomalyAction,
  setDuplicateGroupAction,
  setInvalidValueAction,
  startDatasetAnalysis,
} from '../services/analysisService';
import { getDatasetDetail } from '../services/datasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatDateTime } from '../utils/formatters';
import { computeAllTabCounts } from '../utils/suggestionStatus';

export default function AnalysisDashboardPage() {
  const { id: datasetIdParam, runId: runIdParam } = useParams();
  const [searchParams, setSearchParams] = useSearchParams();
  const navigate = useNavigate();
  const toast = useToast();

  const [activeRunId, setActiveRunId] = useState(runIdParam ? Number(runIdParam) : null);
  const [datasetInfo, setDatasetInfo] = useState(null);
  const [statusData, setStatusData] = useState(null);
  const [results, setResults] = useState(null);
  const [loading, setLoading] = useState(true);
  const [starting, setStarting] = useState(false);
  const [applying, setApplying] = useState(false);
  const [reanalyzing, setReanalyzing] = useState(false);
  const [error, setError] = useState('');
  const [activeTab, setActiveTab] = useState('overview');

  const startingRef = useRef(false);
  const applyingRef = useRef(false);
  const reanalyzingRef = useRef(false);
  const applyingAnomalyIdsRef = useRef(new Set());

  const triggerAnalysis = useCallback(
    async (dsId) => {
      if (!dsId || startingRef.current) return;
      startingRef.current = true;
      setStarting(true);
      setError('');
      setResults(null);
      try {
        const res = await startDatasetAnalysis(dsId);
        const newRun = res.run;
        setActiveRunId(newRun.id);
        setStatusData({
          run_id: newRun.id,
          dataset_id: newRun.dataset_id,
          status: newRun.status,
          current_stage: newRun.current_stage,
          agent_states: newRun.agent_states,
          total_issues: 0,
          affected_rows: 0,
        });
        if (searchParams.get('start')) {
          setSearchParams({});
        }
      } catch (err) {
        setError(extractApiError(err, 'Unable to start dataset analysis.'));
      } finally {
        startingRef.current = false;
        setStarting(false);
      }
    },
    [searchParams, setSearchParams]
  );

  // Initial resolution: either runIdParam or datasetIdParam
  useEffect(() => {
    let active = true;
    async function init() {
      setLoading(true);
      setError('');
      try {
        if (runIdParam) {
          setActiveRunId(Number(runIdParam));
          setLoading(false);
          return;
        }
        if (datasetIdParam) {
          const ds = await getDatasetDetail(datasetIdParam);
          if (!active) return;
          setDatasetInfo(ds);

          const shouldAutoStart = searchParams.get('start') === '1';
          if (shouldAutoStart) {
            await triggerAnalysis(datasetIdParam);
            if (active) setLoading(false);
            return;
          }

          const runs = await listDatasetAnalyses(datasetIdParam);
          if (!active) return;
          if (runs.length > 0) {
            setActiveRunId(runs[0].id);
          } else {
            await triggerAnalysis(datasetIdParam);
          }
        }
      } catch (err) {
        if (active) setError(extractApiError(err, 'Unable to initialize analysis view.'));
      } finally {
        if (active) setLoading(false);
      }
    }
    init();
    return () => {
      active = false;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [datasetIdParam, runIdParam]);

  // Poll status until completed/failed, then load full results
  useEffect(() => {
    if (!activeRunId) return;
    let cancelled = false;
    let timer = null;

    async function poll() {
      try {
        const st = await getAnalysisStatus(activeRunId);
        if (cancelled) return;
        setStatusData(st);

        if (st.status === 'completed') {
          const resData = await getAnalysisResults(activeRunId);
          if (cancelled) return;
          setResults(resData);
          setLoading(false);
        } else if (st.status === 'failed') {
          setError(st.error_message || 'Multi-agent analysis failed.');
          setLoading(false);
        } else {
          setLoading(false);
          timer = setTimeout(poll, 850);
        }
      } catch (err) {
        if (!cancelled) {
          setError(extractApiError(err, 'Failed to check analysis status.'));
          setLoading(false);
        }
      }
    }

    poll();
    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
    };
  }, [activeRunId]);

  const handleDecision = async (suggestionId, decision) => {
    try {
      const res = await decideCorrectionSuggestion(suggestionId, decision);
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) =>
                s.id === suggestionId ? res.suggestion : s
              ),
            }
          : prev
      );
      toast.success(`Suggestion ${decision}.`);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to record decision.'));
    }
  };

  const handleBulkDecision = async (suggestionIds, decision) => {
    if (!activeRunId) return;
    try {
      const res = await bulkDecideSuggestions(activeRunId, suggestionIds, decision);
      const updatedMap = new Map(res.suggestions.map((s) => [s.id, s]));
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) => updatedMap.get(s.id) || s),
            }
          : prev
      );
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update selected suggestions.'));
    }
  };

  const handleApplyCorrections = async (options = {}) => {
    if (!activeRunId || applyingRef.current) return null;
    applyingRef.current = true;
    setApplying(true);
    try {
      const res = await applyApprovedCorrections(activeRunId, options);
      toast.success(res.message, 'Cleaned Dataset Updated');
      const fresh = await getAnalysisResults(activeRunId);
      setResults(fresh);
      return res;
    } catch (err) {
      const msg = extractApiError(err, 'Unable to apply approved corrections.');
      toast.error(msg);
      if (options?.includeAnomalyReviews) {
        throw new Error(msg);
      }
      return null;
    } finally {
      applyingRef.current = false;
      setApplying(false);
    }
  };

  const handleDownloadCleaned = async (filename, exportId) => {
    try {
      await downloadCleanedDataset(activeRunId, filename, exportId);
      toast.success(`Downloading ${filename}`);
    } catch (err) {
      toast.error(extractApiError(err, 'Unable to download cleaned dataset.'));
    }
  };

  const handleReanalyzeCleaned = async (exportId) => {
    if (!activeRunId || reanalyzingRef.current) return;
    reanalyzingRef.current = true;
    setReanalyzing(true);
    try {
      const res = await reanalyzeCleanedDataset(activeRunId, exportId);
      toast.info(res.message, 'Re-analysis Started');
      setResults(null);
      setActiveRunId(res.run.id);
      navigate(`/analysis/${res.run.id}`);
    } catch (err) {
      toast.error(extractApiError(err, 'Unable to start cleaned dataset re-analysis.'));
    } finally {
      reanalyzingRef.current = false;
      setReanalyzing(false);
    }
  };

  const handleChangeMissingMethod = async (columnName, methodKey) => {
    if (!activeRunId) return;
    try {
      const res = await changeMissingValueMethod(activeRunId, columnName, methodKey);
      const updatedMap = new Map(res.suggestions.map((s) => [s.id, s]));
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) => updatedMap.get(s.id) || s),
            }
          : prev
      );
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to change missing-value strategy.'));
    }
  };

  const handleDuplicateAction = async (groupId, action, primaryRow = null) => {
    if (!activeRunId) return;
    try {
      const res = await setDuplicateGroupAction(activeRunId, groupId, action, primaryRow);
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) =>
                s.id === res.suggestion.id ? res.suggestion : s
              ),
            }
          : prev
      );
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to update duplicate group action.'));
    }
  };

  const handleRescanDuplicates = async (config) => {
    if (!activeRunId) return;
    try {
      const res = await rescanDuplicates(activeRunId, config);
      setResults((prev) => {
        if (!prev) return prev;
        const nonAppliedFiltered = prev.suggestions.filter(
          (s) => s.issue_category !== 'duplicate' || s.status === 'applied'
        );
        return {
          ...prev,
          suggestions: [...nonAppliedFiltered, ...res.suggestions],
          summary_report: {
            ...(prev.summary_report || {}),
            duplicate_overview: res.duplicate_overview,
          },
        };
      });
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to re-scan duplicates.'));
    }
  };

  const handleRescanAnomalies = async (thresholdConfig) => {
    if (!activeRunId) return;
    try {
      const res = await rescanAnomalies(activeRunId, thresholdConfig);
      setResults((prev) => {
        if (!prev) return prev;
        const incomingIds = new Set((res.suggestions || []).map((s) => s.id));
        const nonAnomOrApplied = prev.suggestions.filter(
          (s) =>
            (s.issue_category !== 'statistical_anomaly' || s.status === 'applied') &&
            !incomingIds.has(s.id)
        );
        return {
          ...prev,
          suggestions: [...nonAnomOrApplied, ...(res.suggestions || [])],
          summary_report: {
            ...(prev.summary_report || {}),
            anomaly_overview: res.anomaly_overview,
            anomaly_model_config: res.anomaly_model_config,
          },
        };
      });
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to re-scan anomalies with updated thresholds.'));
    }
  };

  const handleAnomalyAction = async (
    suggestionId,
    action,
    replacementValue = null,
    notes = null
  ) => {
    if (!activeRunId) return null;
    try {
      const res = await setAnomalyAction(
        activeRunId,
        suggestionId,
        action,
        replacementValue,
        notes
      );
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) =>
                s.id === res.suggestion.id ? res.suggestion : s
              ),
            }
          : prev
      );
      toast.success(res.message);
      return res;
    } catch (err) {
      const msg = extractApiError(err, 'Failed to update anomaly status.');
      toast.error(msg);
      throw new Error(msg);
    }
  };

  const handleApplyAnomalyCorrection = async (suggestionId) => {
    if (!activeRunId || applyingAnomalyIdsRef.current.has(suggestionId)) return null;
    applyingAnomalyIdsRef.current.add(suggestionId);
    try {
      const res = await applyAnomalyCorrection(activeRunId, suggestionId);
      const fresh = await getAnalysisResults(activeRunId);
      setResults(fresh);
      toast.success(res.message, 'Cleaned Dataset Updated');
      return res;
    } catch (err) {
      const msg = extractApiError(err, 'Unable to apply anomaly correction.');
      toast.error(msg);
      throw new Error(msg);
    } finally {
      applyingAnomalyIdsRef.current.delete(suggestionId);
    }
  };

  const handleBulkAnomalyAction = async (suggestionIds, action, notes = null) => {
    if (!activeRunId) return null;
    try {
      const res = await bulkAnomalyAction(activeRunId, suggestionIds, action, notes);
      const updatedMap = new Map((res.suggestions || []).map((s) => [s.id, s]));
      if (updatedMap.size > 0) {
        setResults((prev) =>
          prev
            ? {
                ...prev,
                suggestions: prev.suggestions.map((s) => updatedMap.get(s.id) || s),
              }
            : prev
        );
      }
      if (res.failed_count > 0 && res.succeeded_count === 0) {
        toast.error(res.message);
      } else if (res.failed_count > 0) {
        toast.info(res.message);
      } else {
        toast.success(res.message);
      }
      return res;
    } catch (err) {
      const msg = extractApiError(err, 'Failed to apply bulk anomaly action.');
      toast.error(msg);
      throw new Error(msg);
    }
  };

  const handleInvalidAction = async (
    suggestionId,
    action,
    customValue = null,
    extra = {}
  ) => {
    if (!activeRunId) return null;
    try {
      const res = await setInvalidValueAction(
        activeRunId,
        suggestionId,
        action,
        customValue,
        null,
        extra
      );
      setResults((prev) =>
        prev
          ? {
              ...prev,
              suggestions: prev.suggestions.map((s) =>
                s.id === res.suggestion.id ? res.suggestion : s
              ),
            }
          : prev
      );
      toast.success(res.message);
      return res;
    } catch (err) {
      const msg = extractApiError(err, 'Failed to update invalid-value correction.');
      toast.error(msg);
      throw new Error(msg);
    }
  };

  const handleRescanInvalidValues = async (validationRules) => {
    if (!activeRunId) return;
    try {
      const res = await rescanInvalidValues(activeRunId, validationRules);
      setResults((prev) => {
        if (!prev) return prev;
        const nonAppliedFiltered = prev.suggestions.filter(
          (s) => s.issue_category !== 'confirmed_rule_violation' || s.status === 'applied'
        );
        return {
          ...prev,
          suggestions: [...nonAppliedFiltered, ...res.suggestions],
          summary_report: {
            ...(prev.summary_report || {}),
            invalid_overview: res.invalid_overview,
          },
        };
      });
      toast.success(res.message);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to re-scan validation rules.'));
    }
  };

  const tabCounts = useMemo(
    () => computeAllTabCounts(results?.suggestions || []),
    [results?.suggestions]
  );

  const latestCleanedExport = results?.cleaned_exports?.[0] || null;
  const latestValidationReport = latestCleanedExport?.validation_report || null;
  const cleanedUnresolvedDupGroups = Number(
    latestValidationReport?.duplicate_validation?.remaining_unresolved_groups || 0
  );
  const duplicateTabActionableCount = latestValidationReport?.duplicate_validation
    ? Math.max(tabCounts.duplicate.actionable, cleanedUnresolvedDupGroups)
    : tabCounts.duplicate.actionable;

  const fallbackColumns = useMemo(
    () =>
      (results?.summary_report?.column_quality || []).map((c) => ({
        name: c.column,
        dtype: c.dtype,
      })),
    [results?.summary_report?.column_quality]
  );

  const resolvedDatasetId =
    results?.run?.dataset_id || statusData?.dataset_id || datasetIdParam;
  const resolvedDatasetName =
    results?.dataset_filename || datasetInfo?.filename || `Dataset #${resolvedDatasetId || ''}`;
  const isRunning =
    statusData && (statusData.status === 'pending' || statusData.status === 'running');

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        {/* Top Context Header */}
        <div className="flex flex-col justify-between gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center">
          <div>
            <Link
              to={resolvedDatasetId ? `/datasets/${resolvedDatasetId}` : '/datasets'}
              className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to Dataset Preview
            </Link>
            <div className="mt-2 flex flex-wrap items-center gap-2.5">
              <h1 className="text-2xl font-bold tracking-tight text-[#101828]">
                AI Quality Analysis &mdash; {resolvedDatasetName}
              </h1>
              {results?.run?.dataset_version && (
                <span className="inline-flex items-center rounded-full border border-sky-200 bg-[#F4FAFF] px-3 py-0.5 font-mono text-[11px] font-semibold text-[#101828]">
                  Version: {results.run.dataset_version}
                </span>
              )}
              {results?.summary_report?.gemini_used && (
                <span className="inline-flex items-center gap-1 rounded-full border border-sky-200 bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
                  <Sparkles className="h-3 w-3 text-sky-500" />
                  Gemini AI Enabled
                </span>
              )}
            </div>
            {results?.run?.completed_at && (
              <p className="mt-1 text-xs text-ink-subtle">
                Run #{results.run.id} completed {formatDateTime(results.run.completed_at)} &bull;{' '}
                {results.dataset_rows} rows &times; {results.dataset_columns} columns
              </p>
            )}
          </div>

          {resolvedDatasetId && (
            <button
              type="button"
              disabled={starting || isRunning}
              onClick={() => {
                if (runIdParam) {
                  navigate(`/datasets/${resolvedDatasetId}/analysis?start=1`);
                } else {
                  triggerAnalysis(resolvedDatasetId);
                }
              }}
              className="inline-flex items-center justify-center gap-2 rounded-xl bg-[#101828] px-4 py-2.5 text-xs font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] disabled:cursor-not-allowed disabled:opacity-60"
            >
              {starting || isRunning ? (
                <>
                  <RefreshCw className="h-3.5 w-3.5 animate-spin text-brand-400" />
                  Analysis Running...
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5 text-brand-400" />
                  Re-run Analysis
                </>
              )}
            </button>
          )}
        </div>

        {/* Loading Skeleton */}
        {loading && !statusData && (
          <div className="space-y-4 rounded-2xl border border-sky-200/80 bg-white p-6">
            <SkeletonBlock className="h-6 w-64" />
            <SkeletonBlock className="h-4 w-96" />
            <SkeletonBlock className="h-40 w-full" />
          </div>
        )}

        {/* Error State */}
        {error && (
          <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6">
            <div className="flex items-start gap-3">
              <AlertCircle className="mt-0.5 h-5 w-5 shrink-0 text-rose-600" />
              <div>
                <h2 className="text-sm font-semibold text-rose-900">
                  Analysis Encountered an Error
                </h2>
                <p className="mt-1 text-xs text-rose-700">{error}</p>
              </div>
            </div>
          </div>
        )}

        {/* Live Agent Progress Screen */}
        {isRunning && (
          <AnalysisProgressScreen
            datasetName={resolvedDatasetName}
            currentStage={statusData.current_stage}
            agentStates={statusData.agent_states}
          />
        )}

        {/* Completed Analysis Dashboard */}
        {results && statusData?.status === 'completed' && (
          <div className="space-y-6">
            {/* Supervisor Executive Summary */}
            {results.summary_report?.executive_summary && (
              <div className="flex items-start gap-3.5 rounded-2xl border border-sky-200/90 bg-gradient-to-r from-white to-[#F4FAFF] p-5 shadow-card">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl bg-[#101828] text-brand-400">
                  <Bot className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-xs font-bold uppercase tracking-wider text-sky-700">
                    Supervisor Agent Summary
                  </p>
                  <p className="mt-1 text-sm leading-relaxed text-[#101828]">
                    {results.summary_report.executive_summary}
                  </p>
                  {(results.summary_report?.potential_improvements?.length > 0 ||
                    results.summary_report?.semantic_inconsistencies?.length > 0) && (
                    <div className="mt-3 grid grid-cols-1 gap-3 border-t border-sky-100 pt-3 sm:grid-cols-2">
                      {results.summary_report?.potential_improvements?.length > 0 && (
                        <div>
                          <p className="text-[11px] font-semibold text-sky-700">
                            Recommended Improvements (Gemini AI)
                          </p>
                          <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-ink-muted">
                            {results.summary_report.potential_improvements.map((imp, i) => (
                              <li key={i}>{imp}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                      {results.summary_report?.semantic_inconsistencies?.length > 0 && (
                        <div>
                          <p className="text-[11px] font-semibold text-amber-700">
                            Potential Semantic Notes
                          </p>
                          <ul className="mt-1 list-disc space-y-0.5 pl-4 text-xs text-ink-muted">
                            {results.summary_report.semantic_inconsistencies.map((sem, i) => (
                              <li key={i}>{sem}</li>
                            ))}
                          </ul>
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}

            {/* Newly Discovered Issues Banner (Explicit Re-analysis) */}
            {results.run?.run_mode === 'explicit_reanalysis' &&
              results.summary_report?.newly_discovered_anomalies?.length > 0 && (
                <div className="rounded-2xl border border-amber-200 bg-amber-50/70 p-4 shadow-card">
                  <p className="text-xs font-bold uppercase tracking-wider text-amber-900">
                    Newly Discovered Statistical Anomalies on {results.run.dataset_version} (
                    {results.summary_report.newly_discovered_anomalies.length})
                  </p>
                  <p className="mt-1 text-xs text-amber-800">
                    These observations appeared after distribution shifts from earlier corrections.
                    They are separated for manual review and do not trigger automatic replacement:
                  </p>
                  <div className="mt-2.5 flex flex-wrap gap-2">
                    {results.summary_report.newly_discovered_anomalies.map((anom, idx) => (
                      <span
                        key={idx}
                        className="rounded-lg border border-amber-200 bg-white px-2.5 py-1 font-mono text-[11px] font-semibold text-amber-900"
                      >
                        {anom.column_name} (Row {anom.row_number}): {anom.suspicious_value} [score{' '}
                        {anom.anomaly_score}]
                      </span>
                    ))}
                  </div>
                </div>
              )}

            {/* Generalized 4-Way Validation Classification Overview */}
            {(() => {
              const sug = results.suggestions || [];
              const invItems = sug.filter((s) => s.issue_category === 'confirmed_rule_violation');
              const needsReviewCnt = invItems.filter((s) => {
                const ref = s.evidence?.reference_values || {};
                const prop = String(s.proposed_value || '');
                return (
                  ref.finding_classification === 'uncertain' ||
                  ref.uncertain === true ||
                  prop.startsWith('Needs human review') ||
                  prop.startsWith('Uncertain')
                );
              }).length;
              const invalidCnt = invItems.length - needsReviewCnt;
              const anomItems = sug.filter((s) => s.issue_category === 'statistical_anomaly');
              const verifiedValidAnom = anomItems.filter(
                (s) =>
                  s.status === 'verified' ||
                  s.status === 'verified_legitimate' ||
                  s.review_status === 'verified_legitimate'
              ).length;
              const anomalyCnt = anomItems.length - verifiedValidAnom;
              const healthyCols = (results.summary_report?.column_quality || []).filter(
                (c) => c.status === 'Healthy'
              ).length;
              const totalCols = results.dataset_columns || (results.summary_report?.column_quality || []).length;
              return (
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {[
                    {
                      label: 'Invalid',
                      value: invalidCnt,
                      sub: 'Confirmed rule/type/format violations',
                      cls: 'border-rose-200/80 text-rose-700',
                    },
                    {
                      label: 'Anomaly',
                      value: anomalyCnt,
                      sub: 'Unusual statistical / rare observations',
                      cls: 'border-amber-200/80 text-amber-800',
                    },
                    {
                      label: 'Needs Review',
                      value: needsReviewCnt,
                      sub: 'Uncertain heuristic / possible variants',
                      cls: 'border-indigo-200/80 text-indigo-800',
                    },
                    {
                      label: 'Valid',
                      value: `${healthyCols}/${totalCols} cols`,
                      sub: `${verifiedValidAnom} verified legitimate extreme(s)`,
                      cls: 'border-emerald-200/80 text-emerald-700',
                    },
                  ].map((card) => (
                    <div
                      key={card.label}
                      className={`rounded-2xl border bg-white/95 px-4 py-3 shadow-card ${card.cls}`}
                    >
                      <p className="text-[11px] font-bold uppercase tracking-wider">{card.label}</p>
                      <p className="mt-0.5 font-mono text-xl font-bold text-[#101828]">{card.value}</p>
                      <p className="mt-0.5 text-[10px] text-ink-subtle">{card.sub}</p>
                    </div>
                  ))}
                </div>
              );
            })()}

            {/* 8 Category-Specific & Consolidated Navigation Tabs */}
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-sky-200/80 bg-white/95 p-2 shadow-card">
              <div className="flex flex-wrap items-center gap-1.5">
                {[
                  { key: 'overview', label: 'Quality Score & Charts' },
                  {
                    key: 'findings',
                    label: `Agent Findings & Columns (${results.findings.length})`,
                  },
                  {
                    key: 'duplicates',
                    label: `Duplicate Review (${duplicateTabActionableCount})`,
                  },
                  {
                    key: 'missing_values',
                    label: `Missing Values (${tabCounts.missing_value.actionable})`,
                  },
                  {
                    key: 'invalid_values',
                    label: `Invalid Values (${tabCounts.confirmed_rule_violation.actionable})`,
                  },
                  {
                    key: 'inconsistencies',
                    label: `Inconsistencies (${tabCounts.formatting_inconsistency.actionable})`,
                  },
                  {
                    key: 'anomalies',
                    label: `Anomalies (${tabCounts.statistical_anomaly.actionable})`,
                  },
                  {
                    key: 'corrections',
                    label: `All Corrections (${tabCounts.all.actionable})`,
                  },
                ].map((tab) => (
                  <button
                    key={tab.key}
                    type="button"
                    onClick={() => setActiveTab(tab.key)}
                    className={`rounded-xl px-3.5 py-2 text-xs font-semibold transition-all ${
                      activeTab === tab.key
                        ? 'bg-[#101828] text-white shadow-sm'
                        : 'text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {activeTab !== 'anomalies' &&
                results.suggestions.some((s) => s.status === 'approved') && (
                <button
                  type="button"
                  disabled={applying}
                  onClick={() => handleApplyCorrections()}
                  className="inline-flex items-center gap-1.5 rounded-xl bg-emerald-600 px-3.5 py-2 text-xs font-semibold text-white shadow-sm hover:bg-emerald-700 disabled:opacity-60"
                >
                  {applying
                    ? 'Applying...'
                    : `Apply ${results.suggestions.filter((s) => s.status === 'approved').length} Approved`}
                </button>
              )}
            </div>

            {activeTab === 'overview' && (
              <QualityScoreSection
                qualityScore={results.quality_score}
                totalIssues={results.run.total_issues}
                affectedRows={results.run.affected_rows}
                totalRows={results.dataset_rows}
                columnQuality={results.summary_report?.column_quality || []}
              />
            )}

            {activeTab === 'findings' && (
              <FindingsAndColumnsSection
                agentStates={results.run.agent_states}
                columnQuality={results.summary_report?.column_quality || []}
                findings={results.findings}
              />
            )}

            {activeTab === 'duplicates' && (
              <DuplicateReviewPanel
                suggestions={results.suggestions}
                duplicateOverview={results.summary_report?.duplicate_overview || {}}
                latestValidationReport={latestValidationReport}
                latestCleanedExportId={latestCleanedExport?.id || null}
                onDuplicateAction={handleDuplicateAction}
                onRescanDuplicates={handleRescanDuplicates}
                onBulkDecide={handleBulkDecision}
                onReanalyzeCleaned={handleReanalyzeCleaned}
                reanalyzing={reanalyzing}
              />
            )}

            {activeTab === 'missing_values' && (
              <MissingValuesTabPanel
                suggestions={results.suggestions}
                missingOverview={results.summary_report?.missing_overview || {}}
                onBulkDecide={handleBulkDecision}
                onChangeMissingMethod={handleChangeMissingMethod}
              />
            )}

            {activeTab === 'invalid_values' && (
              <InvalidValuesTabPanel
                datasetId={resolvedDatasetId}
                runId={activeRunId}
                suggestions={results.suggestions}
                findings={results.findings}
                invalidOverview={results.summary_report?.invalid_overview || {}}
                fallbackColumns={fallbackColumns}
                onDecide={handleDecision}
                onInvalidAction={handleInvalidAction}
                onRescanInvalidValues={handleRescanInvalidValues}
              />
            )}

            {activeTab === 'inconsistencies' && (
              <InconsistenciesTabPanel
                suggestions={results.suggestions}
                findings={results.findings}
                onDecide={handleDecision}
                onBulkDecide={handleBulkDecision}
              />
            )}

            {activeTab === 'anomalies' && (
              <AnomaliesTabPanel
                suggestions={results.suggestions}
                anomalyOverview={results.summary_report?.anomaly_overview || {}}
                modelConfig={results.summary_report?.anomaly_model_config || {}}
                cleanedExports={results.cleaned_exports || []}
                applying={applying}
                onApplyChanges={() => handleApplyCorrections({ includeAnomalyReviews: true })}
                onAnomalyAction={handleAnomalyAction}
                onApplyAnomalyCorrection={handleApplyAnomalyCorrection}
                onBulkAnomalyAction={handleBulkAnomalyAction}
                onRescanAnomalies={handleRescanAnomalies}
                onDownloadCleaned={handleDownloadCleaned}
                onReanalyzeCleaned={handleReanalyzeCleaned}
                reanalyzing={reanalyzing}
              />
            )}

            {activeTab === 'corrections' && (
              <CorrectionsReviewPanel
                suggestions={results.suggestions}
                cleanedExports={results.cleaned_exports || []}
                geminiUsed={Boolean(results.summary_report?.gemini_used)}
                geminiStatus={results.summary_report?.gemini_status || 'not_configured'}
                onDecide={handleDecision}
                onBulkDecide={handleBulkDecision}
                onApplyCorrections={() => handleApplyCorrections()}
                onDownloadCleaned={handleDownloadCleaned}
                onReanalyzeCleaned={handleReanalyzeCleaned}
                applying={applying}
                reanalyzing={reanalyzing}
              />
            )}
          </div>
        )}
      </PageTransition>
    </DashboardLayout>
  );
}
