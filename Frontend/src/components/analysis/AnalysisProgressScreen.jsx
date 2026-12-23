import React from 'react';
import { motion } from 'framer-motion';
import {
  Bot,
  CheckCircle2,
  Clock,
  CopyCheck,
  Loader2,
  SearchCheck,
  ShieldAlert,
  ShieldCheck,
  Wand2,
  XCircle,
} from 'lucide-react';

const AGENT_PIPELINE = [
  {
    key: 'missing_value',
    name: 'Missing Value Detection Agent',
    role: 'Scans null, NaN, and empty string rates per column',
    icon: SearchCheck,
  },
  {
    key: 'duplicate',
    name: 'Duplicate Detection Agent',
    role: 'Detects exact duplicate rows and key-column collisions',
    icon: CopyCheck,
  },
  {
    key: 'anomaly',
    name: 'Anomaly Detection Agent',
    role: 'Runs Scikit-learn Isolation Forest on numerical columns',
    icon: ShieldAlert,
  },
  {
    key: 'data_correction',
    name: 'Data Correction Agent',
    role: 'Generates explainable imputation, text & date fixes',
    icon: Wand2,
  },
  {
    key: 'supervisor',
    name: 'Supervisor Verification (LangGraph)',
    role: 'Combines findings, validates quality score & builds report',
    icon: ShieldCheck,
  },
];

function StatusBadge({ status }) {
  if (status === 'completed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-1 text-[11px] font-semibold text-emerald-700 ring-1 ring-emerald-200">
        <CheckCircle2 className="h-3.5 w-3.5" />
        Completed
      </span>
    );
  }
  if (status === 'running') {
    return (
      <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-2.5 py-1 text-[11px] font-semibold text-sky-700 ring-1 ring-sky-300">
        <Loader2 className="h-3.5 w-3.5 animate-spin text-sky-600" />
        Running
      </span>
    );
  }
  if (status === 'failed') {
    return (
      <span className="inline-flex items-center gap-1 rounded-full bg-rose-50 px-2.5 py-1 text-[11px] font-semibold text-rose-700 ring-1 ring-rose-200">
        <XCircle className="h-3.5 w-3.5" />
        Failed
      </span>
    );
  }
  return (
    <span className="inline-flex items-center gap-1 rounded-full bg-slate-100 px-2.5 py-1 text-[11px] font-medium text-ink-subtle">
      <Clock className="h-3.5 w-3.5" />
      Queued
    </span>
  );
}

export default function AnalysisProgressScreen({
  datasetName,
  currentStage,
  agentStates = {},
}) {
  return (
    <div className="rounded-2xl border border-sky-200/85 bg-white/95 p-6 shadow-elevated sm:p-8">
      <div className="flex flex-col justify-between gap-4 border-b border-sky-100 pb-6 sm:flex-row sm:items-center">
        <div className="flex items-start gap-3.5">
          <div className="flex h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-[#101828] text-brand-400 shadow-sm">
            <Bot className="h-6 w-6 animate-pulse" />
          </div>
          <div>
            <span className="inline-flex items-center gap-1.5 rounded-full bg-[#EAF6FF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
              LangGraph Supervisor Orchestration
            </span>
            <h2 className="mt-1.5 text-xl font-bold tracking-tight text-[#101828]">
              Analyzing {datasetName || 'Dataset'}
            </h2>
            <p className="mt-0.5 text-xs text-ink-muted">
              Current stage:{' '}
              <span className="font-mono font-semibold text-sky-700">
                {currentStage || 'initializing'}
              </span>
            </p>
          </div>
        </div>
      </div>

      <div className="mt-6 space-y-3.5">
        {AGENT_PIPELINE.map((agent, idx) => {
          const Icon = agent.icon;
          const state = agentStates?.[agent.key] || { status: 'queued', message: 'Waiting...' };
          const isRunning = state.status === 'running';
          const isDone = state.status === 'completed';

          return (
            <motion.div
              key={agent.key}
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.25, delay: idx * 0.05 }}
              className={`flex flex-col justify-between gap-3 rounded-2xl border p-4 transition-all sm:flex-row sm:items-center ${
                isRunning
                  ? 'border-brand-400 bg-[#F4FAFF] shadow-card'
                  : isDone
                  ? 'border-emerald-200/80 bg-emerald-50/30'
                  : 'border-sky-100 bg-white'
              }`}
            >
              <div className="flex items-start gap-3.5">
                <div
                  className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ${
                    isRunning
                      ? 'bg-[#101828] text-brand-400'
                      : isDone
                      ? 'bg-emerald-100 text-emerald-700'
                      : 'bg-[#EAF6FF] text-sky-600'
                  }`}
                >
                  <Icon className="h-5 w-5" />
                </div>
                <div>
                  <p className="text-sm font-semibold text-[#101828]">{agent.name}</p>
                  <p className="mt-0.5 text-xs text-ink-muted">
                    {state.summary || state.message || agent.role}
                  </p>
                </div>
              </div>
              <div className="shrink-0">
                <StatusBadge status={state.status} />
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
