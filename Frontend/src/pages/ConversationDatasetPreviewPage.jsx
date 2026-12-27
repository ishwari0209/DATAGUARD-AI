import React, { useCallback, useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  Bot,
  Loader2,
  MessageSquare,
  Play,
  Settings2,
  Sparkles,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  configureConversationColumns,
  previewConversationDataset,
  startConversationAnalysis,
} from '../services/conversationDatasetService';
import { extractApiError } from '../services/api';
import { useToast } from '../context/ToastContext';
import { formatBytes, formatNumber } from '../utils/formatters';

export default function ConversationDatasetPreviewPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const toast = useToast();

  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [savingCols, setSavingCols] = useState(false);
  const [launching, setLaunching] = useState(false);
  const [error, setError] = useState('');

  const [convCol, setConvCol] = useState('');
  const [turnCol, setTurnCol] = useState('');
  const [speakerCol, setSpeakerCol] = useState('');
  const [messageCol, setMessageCol] = useState('');
  const [timestampCol, setTimestampCol] = useState('');
  const [validRolesInput, setValidRolesInput] = useState('');
  const [enforceAlternation, setEnforceAlternation] = useState(false);

  const loadPreview = useCallback(async () => {
    try {
      setLoading(true);
      setError('');
      const data = await previewConversationDataset(id, 30);
      setPreview(data);
      const ds = data.dataset;
      setConvCol(ds.selected_conversation_column || '');
      setTurnCol(ds.selected_turn_column || '');
      setSpeakerCol(ds.selected_speaker_column || '');
      setMessageCol(ds.selected_message_column || '');
      setTimestampCol(ds.selected_timestamp_column || '');
    } catch (err) {
      setError(extractApiError(err, 'Failed to load conversational dataset preview.'));
    } finally {
      setLoading(false);
    }
  }, [id]);

  useEffect(() => {
    loadPreview();
  }, [loadPreview]);

  const handleSaveMapping = async () => {
    try {
      setSavingCols(true);
      await configureConversationColumns(id, {
        selected_conversation_column: convCol || '',
        selected_turn_column: turnCol || '',
        selected_speaker_column: speakerCol || '',
        selected_message_column: messageCol || undefined,
        selected_timestamp_column: timestampCol || '',
      });
      toast.success('Conversational schema mapping updated.', 'Schema Saved');
      await loadPreview();
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to save column mapping.'));
    } finally {
      setSavingCols(false);
    }
  };

  const handleLaunchAnalysis = async () => {
    try {
      setLaunching(true);
      const validRoles = validRolesInput
        .split(',')
        .map((r) => r.trim())
        .filter(Boolean);
      const run = await startConversationAnalysis(id, {
        conversation_column: convCol || '',
        turn_column: turnCol || '',
        speaker_column: speakerCol || '',
        message_column: messageCol || undefined,
        timestamp_column: timestampCol || '',
        valid_roles: validRoles,
        enforce_turn_alternation: enforceAlternation,
      });
      toast.success('Conversational Quality Pipeline launched.', 'Analysis Started');
      navigate(`/conversation-analysis/${run.id}`);
    } catch (err) {
      toast.error(extractApiError(err, 'Failed to start conversational quality analysis.'));
      setLaunching(false);
    }
  };

  if (loading) {
    return (
      <DashboardLayout>
        <div className="flex items-center justify-center gap-3 rounded-2xl border border-sky-200/80 bg-white/95 p-16 shadow-card text-sm text-ink-muted">
          <Loader2 className="h-5 w-5 animate-spin text-sky-600" />
          <span>Loading conversational dataset preview...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (error || !preview) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-rose-200 bg-rose-50 p-6 text-sm text-rose-700">
          {error || 'Unable to load conversational dataset.'}
        </div>
      </DashboardLayout>
    );
  }

  const ds = preview.dataset;
  const stats = preview.stats || {};
  const cols = ds.available_columns || [];
  const sampleRecords = preview.sample_records || [];

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <div className="flex flex-col gap-4 rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card sm:flex-row sm:items-center sm:justify-between">
          <div>
            <Link
              to="/datasets"
              className="inline-flex items-center gap-1 text-xs font-semibold text-sky-700 hover:text-sky-900"
            >
              <ArrowLeft className="h-3.5 w-3.5" />
              Back to My Datasets
            </Link>
            <div className="mt-2 flex items-center gap-3">
              <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-[#EAF6FF] text-sky-600">
                <MessageSquare className="h-5 w-5" />
              </div>
              <div>
                <h1 className="text-xl font-bold text-[#101828]">{ds.filename}</h1>
                <p className="text-xs text-ink-muted uppercase">
                  Conversational ({ds.file_type}) &bull; {formatBytes(ds.file_size)} &bull; Encoding: {ds.detected_encoding}
                </p>
              </div>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-2.5">
            {ds.latest_run_id && (
              <Link
                to={`/conversation-analysis/${ds.latest_run_id}`}
                className="inline-flex items-center gap-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] px-4 py-2.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
              >
                <Sparkles className="h-3.5 w-3.5 text-sky-600" />
                View Latest Results
              </Link>
            )}
            <button
              type="button"
              disabled={launching}
              onClick={handleLaunchAnalysis}
              className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-sm font-semibold text-white shadow-sm hover:bg-[#1D2939] disabled:opacity-50"
            >
              {launching ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  Launching...
                </>
              ) : (
                <>
                  <Play className="h-4 w-4 text-brand-400" />
                  Run Conversational Analysis
                </>
              )}
            </button>
          </div>
        </div>

        {/* Conversation Structure Summary Cards */}
        <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
          {[
            { label: 'Total Conversations', value: formatNumber(stats.total_conversations) },
            { label: 'Total Messages / Turns', value: formatNumber(stats.total_records) },
            { label: 'Avg Turns / Conversation', value: stats.avg_turns_per_conversation ?? 0 },
            { label: 'Empty Messages', value: formatNumber(stats.empty_messages) },
            { label: 'Speaker Roles', value: Object.keys(stats.speaker_roles || {}).length },
          ].map((card) => (
            <div key={card.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
              <p className="text-[11px] font-semibold uppercase text-ink-subtle">{card.label}</p>
              <p className="mt-1.5 text-2xl font-bold text-[#101828]">{card.value}</p>
            </div>
          ))}
        </div>

        {/* Configurable Conversational Schema Mapping */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-sm font-bold text-[#101828] flex items-center gap-2">
                <Settings2 className="h-4 w-4 text-sky-600" />
                Conversational Schema &amp; Column Mapping
              </h2>
              <p className="text-xs text-ink-muted mt-0.5">
                Map conversation ID, turn sequence, speaker role, message content, and timestamp columns.
              </p>
            </div>
            <button
              type="button"
              disabled={savingCols}
              onClick={handleSaveMapping}
              className="rounded-xl border border-sky-200 bg-[#F5FAFF] px-4 py-2 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF] disabled:opacity-50"
            >
              {savingCols ? 'Saving...' : 'Apply Schema Mapping'}
            </button>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
            {[
              { label: 'Conversation ID Column', val: convCol, setter: setConvCol, optional: true },
              { label: 'Turn Number Column', val: turnCol, setter: setTurnCol, optional: true },
              { label: 'Speaker Role Column', val: speakerCol, setter: setSpeakerCol, optional: true },
              { label: 'Message Content Column', val: messageCol, setter: setMessageCol, optional: false },
              { label: 'Timestamp Column', val: timestampCol, setter: setTimestampCol, optional: true },
            ].map((field) => (
              <div key={field.label}>
                <label className="mb-1 block text-xs font-semibold text-[#101828]">{field.label}</label>
                <select
                  value={field.val}
                  onChange={(e) => field.setter(e.target.value)}
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-xs font-medium text-[#101828] focus:border-brand-400 focus:outline-none"
                >
                  {field.optional && <option value="">None / Not Mapped</option>}
                  {cols.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>
            ))}
          </div>

          <div className="grid grid-cols-1 gap-4 pt-2 border-t border-sky-100 md:grid-cols-2">
            <div>
              <label className="mb-1 block text-xs font-semibold text-[#101828]">
                Expected Speaker Roles (comma-separated, optional)
              </label>
              <input
                type="text"
                value={validRolesInput}
                onChange={(e) => setValidRolesInput(e.target.value)}
                placeholder="e.g. user, assistant, system (leave blank for automatic taxonomy)"
                className="h-10 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-xs text-[#101828] focus:border-brand-400 focus:outline-none"
              />
            </div>
            <div className="flex items-end pb-2">
              <label className="inline-flex items-center gap-2 text-xs font-medium text-[#101828] cursor-pointer">
                <input
                  type="checkbox"
                  checked={enforceAlternation}
                  onChange={(e) => setEnforceAlternation(e.target.checked)}
                  className="h-4 w-4 rounded border-sky-300 text-[#101828]"
                />
                Flag consecutive same-speaker turns within a conversation
              </label>
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5 pt-2 border-t border-sky-100 text-[11px]">
            <span className="inline-flex items-center gap-1 font-semibold text-ink-subtle mr-1">
              <Bot className="h-3.5 w-3.5 text-sky-600" />
              Coordinated Agents:
            </span>
            {[
              'Missing Text Agent (Reused)',
              'Duplicate Text Agent (Reused)',
              'Text Noise Agent (Reused)',
              'Spelling & Grammar Agent (Reused)',
              'Conversation Structure Agent',
              'Conversation Consistency Agent',
              'Conversational Supervisor Agent',
            ].map((ag) => (
              <span
                key={ag}
                className="rounded-md border border-sky-100 bg-[#F7FBFF] px-2 py-0.5 font-medium text-[#101828]"
              >
                {ag}
              </span>
            ))}
          </div>
        </div>

        {/* Sample Turns Preview */}
        <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
          <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-3.5">
            <h2 className="text-sm font-bold text-[#101828]">Conversation Turns Preview</h2>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
              <thead className="bg-[#F5FAFF] text-ink-subtle">
                <tr>
                  <th className="px-4 py-2.5 font-semibold">Row</th>
                  <th className="px-4 py-2.5 font-semibold">Conversation ID</th>
                  <th className="px-4 py-2.5 font-semibold">Turn</th>
                  <th className="px-4 py-2.5 font-semibold">Speaker Role</th>
                  <th className="px-4 py-2.5 font-semibold">Message</th>
                  <th className="px-4 py-2.5 font-semibold">Timestamp</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {sampleRecords.map((rec) => (
                  <tr key={`${rec.row_number}-${rec.record_id}`} className="hover:bg-[#F5FAFF]">
                    <td className="px-4 py-2.5 font-mono text-ink-subtle">{rec.row_number}</td>
                    <td className="px-4 py-2.5 font-mono text-[#101828]">
                      {rec.conversation_id || <span className="italic text-rose-600">missing</span>}
                    </td>
                    <td className="px-4 py-2.5 font-mono">
                      {rec.turn_number ?? <span className="italic text-amber-700">-</span>}
                    </td>
                    <td className="px-4 py-2.5">
                      {rec.speaker_role ? (
                        <span className="rounded-full bg-[#EAF6FF] px-2 py-0.5 font-semibold text-sky-800">
                          {rec.speaker_role}
                        </span>
                      ) : (
                        <span className="italic text-ink-subtle">-</span>
                      )}
                    </td>
                    <td className="max-w-md truncate px-4 py-2.5 text-[#101828]" title={rec.message || ''}>
                      {rec.is_empty_message ? (
                        <span className="italic text-rose-600">(empty message)</span>
                      ) : (
                        rec.message
                      )}
                    </td>
                    <td className="px-4 py-2.5 font-mono text-[11px] text-ink-muted">
                      {rec.timestamp || <span className="italic text-ink-subtle">-</span>}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </PageTransition>
    </DashboardLayout>
  );
}
