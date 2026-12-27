import React from 'react';
import { Link } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  Clock,
  Loader2,
  RefreshCw,
  XCircle,
} from 'lucide-react';

export const CONVERSATION_DISPLAY_AGENTS = [
  'Missing Text Agent',
  'Duplicate Text Agent',
  'Text Noise Agent',
  'Spelling & Grammar Agent',
  'Conversation Structure Agent',
  'Conversation Consistency Agent',
];

const STATUS_LABELS = {
  completed: 'Completed',
  running: 'Running',
  failed: 'Failed',
  pending: 'Pending',
};

function slugifyAgentName(name) {
  return String(name)
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, '_')
    .replace(/^_+|_+$/g, '');
}

function AgentStatusIcon({ status }) {
  if (status === 'completed') {
    return (
      <CheckCircle2
        aria-label="Completed"
        className="w-4 h-4 text-emerald-600 shrink-0"
      />
    );
  }
  if (status === 'running') {
    return (
      <Loader2
        aria-label="Running"
        className="w-4 h-4 animate-spin text-sky-600 shrink-0"
      />
    );
  }
  if (status === 'failed') {
    return (
      <XCircle
        aria-label="Failed"
        className="w-4 h-4 text-rose-600 shrink-0"
      />
    );
  }
  return (
    <Clock
      aria-label="Pending"
      className="w-4 h-4 text-amber-600 shrink-0"
    />
  );
}

export default function ConversationProgressTracker({
  runStatus,
  errorMessage = '',
  retrying = false,
  onRetry,
}) {
  const agentStates = runStatus?.agent_states || {};
  const isFailed = runStatus?.status === 'failed' || Boolean(errorMessage);
  const currentStage =
    runStatus?.current_stage ||
    agentStates?._pipeline?.current_stage_key ||
    (isFailed ? 'failed' : 'initializing');
  const failureDetail =
    errorMessage ||
    runStatus?.error_message ||
    'Conversational analysis encountered an unexpected error.';

  return (
    <div
      data-testid="conversation-progress-tracker"
      className="max-w-4xl mx-auto space-y-6"
    >
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 space-y-4 shadow-card">
        <div className="flex items-center gap-3">
          {isFailed ? (
            <XCircle className="w-6 h-6 text-rose-600 shrink-0" />
          ) : (
            <Loader2 className="w-6 h-6 animate-spin text-sky-600 shrink-0" />
          )}
          <div>
            <h1 className="text-xl font-bold text-[#101828]">
              Running Conversational Quality Detection Pipeline
            </h1>
            <p className="text-xs text-ink-muted mt-0.5">
              Current Stage:{' '}
              <span
                data-testid="conv-current-stage-label"
                className="text-sky-700 font-semibold"
              >
                {currentStage}
              </span>
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3 pt-2">
          {CONVERSATION_DISPLAY_AGENTS.map((name) => {
            const rawState = agentStates?.[name];
            const rawStatus = String(rawState?.status || 'pending').toLowerCase();
            const status = STATUS_LABELS[rawStatus] ? rawStatus : 'pending';
            const statusText = STATUS_LABELS[status];
            const agentKey = slugifyAgentName(name);

            return (
              <div
                key={name}
                data-testid={`conv-agent-card-${agentKey}`}
                data-status={status}
                className="rounded-xl border border-sky-100 bg-[#F7FBFF] p-4 space-y-1.5"
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-semibold text-[#101828]">{name}</span>
                  <AgentStatusIcon status={status} />
                </div>
                <p className="text-xs text-ink-muted">
                  Status:{' '}
                  <span className="capitalize font-medium text-[#101828]">
                    {statusText}
                  </span>
                </p>
              </div>
            );
          })}
        </div>

        {isFailed && (
          <div
            data-testid="conv-progress-error-banner"
            className="rounded-2xl border border-rose-200 bg-rose-50 p-4 space-y-3"
          >
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-start gap-2.5 text-xs text-rose-900">
                <AlertTriangle className="w-4 h-4 text-rose-600 shrink-0 mt-0.5" />
                <div>
                  <p className="font-semibold text-rose-800">
                    Conversational Detection Run Failed
                  </p>
                  <p className="mt-0.5 text-rose-700">{failureDetail}</p>
                </div>
              </div>
              <div className="flex flex-wrap items-center gap-2 shrink-0">
                <Link
                  to="/datasets"
                  className="inline-flex items-center gap-1.5 rounded-xl border border-rose-200 bg-white px-3 py-2 text-xs font-semibold text-rose-800 hover:bg-rose-100/60"
                >
                  <ArrowLeft className="w-3.5 h-3.5" />
                  Back to Datasets
                </Link>
                {onRetry && (
                  <button
                    type="button"
                    disabled={retrying}
                    onClick={onRetry}
                    className="inline-flex items-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-50"
                  >
                    <RefreshCw
                      className={`w-3.5 h-3.5 ${retrying ? 'animate-spin' : ''}`}
                    />
                    {retrying ? 'Retrying...' : 'Retry Analysis'}
                  </button>
                )}
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
