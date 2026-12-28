import React from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clock,
  Layers,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';

export const DEFAULT_EVALUATION_STAGES = [
  { key: 'benchmark_validation', label: 'Benchmark Validation' },
  { key: 'dataset_classification', label: 'Dataset Classification' },
  { key: 'pipeline_selection', label: 'Pipeline Selection' },
  { key: 'agent_execution', label: 'Agent Execution' },
  { key: 'issue_consolidation', label: 'Issue Consolidation' },
  { key: 'ground_truth_comparison', label: 'Ground-Truth Comparison' },
  { key: 'metric_calculation', label: 'Metric Calculation' },
  { key: 'report_generation', label: 'Report Generation' },
];

const STAGE_STATUS_META = {
  completed: {
    text: 'Completed',
    dotClass: 'border-emerald-500 bg-emerald-50 text-emerald-700',
    labelClass: 'text-emerald-800 font-semibold',
  },
  running: {
    text: 'Running',
    dotClass: 'border-sky-500 bg-sky-50 text-sky-700',
    labelClass: 'text-sky-800 font-bold',
  },
  failed: {
    text: 'Failed',
    dotClass: 'border-rose-500 bg-rose-50 text-rose-700',
    labelClass: 'text-rose-800 font-bold',
  },
  pending: {
    text: 'Pending',
    dotClass: 'border-slate-300 bg-slate-50 text-slate-500',
    labelClass: 'text-ink-subtle',
  },
};

const AGENT_STATUS_LABELS = {
  completed: 'Completed',
  running: 'Running',
  failed: 'Failed',
  pending: 'Pending',
};

function StageStatusIcon({ status }) {
  if (status === 'completed') {
    return <CheckCircle2 aria-label="Completed" className="h-4 w-4 text-emerald-600" />;
  }
  if (status === 'running') {
    return <Loader2 aria-label="Running" className="h-4 w-4 animate-spin text-sky-600" />;
  }
  if (status === 'failed') {
    return <XCircle aria-label="Failed" className="h-4 w-4 text-rose-600" />;
  }
  return <Clock aria-label="Pending" className="h-4 w-4 text-slate-400" />;
}

function AgentStatusBadge({ status }) {
  const norm = AGENT_STATUS_LABELS[status] ? status : 'pending';
  const badgeStyles = {
    completed: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
    running: 'bg-sky-50 text-sky-700 ring-sky-200',
    failed: 'bg-rose-50 text-rose-700 ring-rose-200',
    pending: 'bg-slate-100 text-slate-600 ring-slate-200',
  };
  return (
    <span
      className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${badgeStyles[norm]}`}
    >
      <StageStatusIcon status={norm} />
      {AGENT_STATUS_LABELS[norm]}
    </span>
  );
}

export default function EvaluationProgressTracker({
  statusData,
  onRetry,
  retrying = false,
}) {
  if (!statusData) return null;

  const progressState = statusData.progress_state || {};
  const stagesFromBackend = Array.isArray(progressState.stages) && progressState.stages.length > 0
    ? progressState.stages
    : DEFAULT_EVALUATION_STAGES.map((s, idx) => ({
        ...s,
        status: idx === 0 ? 'running' : 'pending',
      }));

  const isFailed = statusData.status === 'failed';
  const pct = Number(progressState.progress_percentage ?? 0);
  const currentStageLabel =
    progressState.current_stage_label ||
    statusData.current_stage ||
    (isFailed ? 'Failed' : 'Initializing');
  const elapsedMs = progressState.elapsed_ms;

  const agentStates = statusData.agent_states || {};
  const agentNames =
    Array.isArray(statusData.pipeline_agents) && statusData.pipeline_agents.length > 0
      ? statusData.pipeline_agents
      : Object.keys(agentStates);

  return (
    <div
      data-testid="evaluation-progress-tracker"
      className="space-y-5 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card"
    >
      {/* Top Progress Summary */}
      <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
        <div className="flex items-start gap-3">
          {isFailed ? (
            <XCircle className="mt-0.5 h-6 w-6 shrink-0 text-rose-600" />
          ) : (
            <Loader2 className="mt-0.5 h-6 w-6 shrink-0 animate-spin text-sky-600" />
          )}
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <h2 className="text-base font-bold text-[#101828]">
                Running Modality-Aware Evaluation Engine
              </h2>
              {statusData.dataset_type && (
                <span className="rounded-full bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold uppercase text-sky-800">
                  {statusData.dataset_type}
                </span>
              )}
              {(statusData.detected_modalities || []).length > 1 && (
                <span className="rounded-full bg-indigo-50 px-2.5 py-0.5 text-[11px] font-semibold text-indigo-700">
                  Modalities: {statusData.detected_modalities.join(' + ')}
                </span>
              )}
            </div>
            <p className="mt-1 text-xs text-ink-muted">
              Current Stage:{' '}
              <span data-testid="eval-current-stage-label" className="font-semibold text-sky-700">
                {currentStageLabel}
              </span>
              {statusData.pipeline_name && (
                <>
                  {' '}
                  &bull; Pipeline:{' '}
                  <span className="font-semibold text-[#101828]">{statusData.pipeline_name}</span>
                </>
              )}
              {elapsedMs != null && (
                <>
                  {' '}
                  &bull; Elapsed:{' '}
                  <span className="font-mono text-[#101828]">
                    {(Number(elapsedMs) / 1000).toFixed(2)}s
                  </span>
                </>
              )}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-3">
          <div className="text-right">
            <p className="text-[11px] font-semibold uppercase tracking-wider text-ink-subtle">
              Overall Progress
            </p>
            <p data-testid="eval-progress-pct" className="font-mono text-lg font-bold text-[#101828]">
              {pct.toFixed(1)}%
            </p>
          </div>
        </div>
      </div>

      {/* Linear Bar */}
      <div className="h-2 w-full overflow-hidden rounded-full bg-sky-100">
        <div
          className={`h-full transition-all duration-300 ${
            isFailed ? 'bg-rose-500' : 'bg-sky-600'
          }`}
          style={{ width: `${Math.max(4, Math.min(100, pct))}%` }}
        />
      </div>

      {/* 8-Stage Stepper */}
      <div>
        <p className="mb-2.5 text-[11px] font-bold uppercase tracking-wider text-ink-subtle">
          8-Stage Evaluation Pipeline
        </p>
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          {stagesFromBackend.map((stage, idx) => {
            const st = String(stage.status || 'pending').toLowerCase();
            const meta = STAGE_STATUS_META[st] || STAGE_STATUS_META.pending;
            return (
              <div
                key={stage.key}
                data-testid={`eval-stage-${stage.key}`}
                data-status={st}
                className={`flex items-center justify-between gap-2 rounded-xl border p-3 ${meta.dotClass}`}
              >
                <div className="min-w-0">
                  <p className="text-[10px] font-semibold uppercase opacity-75">
                    Stage {idx + 1}
                  </p>
                  <p className={`truncate text-xs ${meta.labelClass}`}>{stage.label}</p>
                </div>
                <StageStatusIcon status={st} />
              </div>
            );
          })}
        </div>
      </div>

      {/* Real-Time Agent Execution Cards */}
      {agentNames.length > 0 && (
        <div>
          <div className="mb-2.5 flex items-center gap-1.5">
            <Layers className="h-3.5 w-3.5 text-sky-600" />
            <p className="text-[11px] font-bold uppercase tracking-wider text-ink-subtle">
              Selected Modality Agents ({agentNames.length})
            </p>
          </div>
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
            {agentNames.map((name) => {
              const info = agentStates[name] || {};
              const st = String(info.status || 'pending').toLowerCase();
              const slug = name.toLowerCase().replace(/[^a-z0-9]+/g, '_');
              return (
                <div
                  key={name}
                  data-testid={`eval-agent-${slug}`}
                  data-status={st}
                  className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-semibold text-[#101828]">{name}</span>
                    <AgentStatusBadge status={st} />
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-3 text-[11px] text-ink-muted">
                    {info.issues_found != null && (
                      <span>
                        Findings: <strong className="font-mono text-[#101828]">{info.issues_found}</strong>
                      </span>
                    )}
                    {info.duration_ms != null && (
                      <span>
                        Time: <strong className="font-mono text-[#101828]">{info.duration_ms} ms</strong>
                      </span>
                    )}
                  </div>
                  {info.error && (
                    <p className="mt-1.5 truncate text-[11px] text-rose-700" title={info.error}>
                      {info.error}
                    </p>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {/* Failure Banner & Retry */}
      {isFailed && (
        <div
          data-testid="eval-progress-error-banner"
          className="flex flex-col justify-between gap-3 rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-900 sm:flex-row sm:items-center"
        >
          <div className="flex items-start gap-2">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
            <div>
              <p className="font-bold text-rose-800">Evaluation Run Failed</p>
              <p className="mt-0.5 text-rose-700">
                {statusData.error_message || 'An error occurred during pipeline execution.'}
              </p>
            </div>
          </div>
          {onRetry && (
            <button
              type="button"
              disabled={retrying}
              onClick={onRetry}
              className="inline-flex shrink-0 items-center gap-1.5 rounded-xl bg-rose-700 px-3.5 py-2 text-xs font-semibold text-white hover:bg-rose-800 disabled:opacity-60"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${retrying ? 'animate-spin' : ''}`} />
              {retrying ? 'Retrying...' : 'Retry Evaluation'}
            </button>
          )}
        </div>
      )}
    </div>
  );
}
