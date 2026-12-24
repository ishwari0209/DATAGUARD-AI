import { useEffect, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  ArrowLeft,
  Play,
  FileText,
  AlertTriangle,
  Loader2,
  SlidersHorizontal,
  CheckCircle2,
  Database,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  configureTextDatasetColumns,
  previewTextDataset,
  startTextAnalysis,
} from '../services/textDatasetService';
import { extractApiError } from '../services/api';
import { formatBytes } from '../utils/formatters';

export default function TextDatasetPreviewPage() {
  const { id } = useParams();
  const navigate = useNavigate();

  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(true);
  const [savingCols, setSavingCols] = useState(false);
  const [startingRun, setStartingRun] = useState(false);
  const [error, setError] = useState('');

  const [textColumn, setTextColumn] = useState('');
  const [labelColumn, setLabelColumn] = useState('');
  const [validLabelsInput, setValidLabelsInput] = useState('');
  const [semanticThreshold, setSemanticThreshold] = useState(0.82);
  const [enableSemantic, setEnableSemantic] = useState(true);
  const [normalizeIgnoreCase, setNormalizeIgnoreCase] = useState(true);
  const [normalizeStripWhitespace, setNormalizeStripWhitespace] = useState(true);
  const [normalizeStripPunctuation, setNormalizeStripPunctuation] = useState(false);
  const [language, setLanguage] = useState('en');

  useEffect(() => {
    let active = true;
    const loadPreview = async () => {
      try {
        setLoading(true);
        setError('');
        const data = await previewTextDataset(id, 20);
        if (!active) return;
        setPreview(data);
        setTextColumn(data.dataset?.selected_text_column || 'text');
        setLabelColumn(data.dataset?.selected_label_column || '');
      } catch (err) {
        if (active) setError(extractApiError(err, 'Failed to load text dataset preview.'));
      } finally {
        if (active) setLoading(false);
      }
    };
    loadPreview();
    return () => {
      active = false;
    };
  }, [id]);

  const handleApplyColumns = async () => {
    try {
      setSavingCols(true);
      setError('');
      const updated = await configureTextDatasetColumns(id, {
        selectedTextColumn: textColumn,
        selectedLabelColumn: labelColumn,
      });
      setPreview(updated);
      setTextColumn(updated.dataset?.selected_text_column || 'text');
      setLabelColumn(updated.dataset?.selected_label_column || '');
    } catch (err) {
      setError(extractApiError(err, 'Failed to update selected columns.'));
    } finally {
      setSavingCols(false);
    }
  };

  const handleStartAnalysis = async () => {
    try {
      setStartingRun(true);
      setError('');
      const validLabels = validLabelsInput
        .split(',')
        .map((item) => item.trim())
        .filter(Boolean);

      const run = await startTextAnalysis(id, {
        text_column: textColumn || undefined,
        label_column: labelColumn || '',
        valid_labels: validLabels,
        semantic_threshold: Number(semanticThreshold),
        enable_semantic_duplicates: enableSemantic,
        normalize_ignore_case: normalizeIgnoreCase,
        normalize_strip_whitespace: normalizeStripWhitespace,
        normalize_collapse_whitespace: true,
        normalize_strip_punctuation: normalizeStripPunctuation,
        language,
      });
      navigate(`/text-analysis/${run.id}`);
    } catch (err) {
      setError(extractApiError(err, 'Failed to start text quality analysis.'));
      setStartingRun(false);
    }
  };

  if (loading) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading text dataset preview &amp; statistics...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (!preview) {
    return (
      <DashboardLayout>
        <div className="space-y-4">
          <Link
            to="/datasets"
            className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700 hover:text-sky-800"
          >
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Datasets
          </Link>
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700">
            {error || 'Text dataset could not be loaded.'}
          </div>
        </div>
      </DashboardLayout>
    );
  }

  const { dataset, stats, sample_records = [], malformed_samples = [] } = preview;
  const availableCols = dataset.available_columns || [];

  const statCards = [
    { label: 'Total Characters', value: stats.total_characters?.toLocaleString() ?? 0 },
    { label: 'Total Words', value: stats.total_words?.toLocaleString() ?? 0 },
    { label: 'Avg Words / Record', value: stats.avg_words_per_record ?? 0 },
    { label: 'Min Text Length', value: `${stats.min_length ?? 0} chars` },
    { label: 'Max Text Length', value: `${stats.max_length ?? 0} chars` },
    { label: 'Empty Text Records', value: stats.empty_records ?? 0, highlight: (stats.empty_records ?? 0) > 0 },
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
                <FileText className="w-6 h-6 text-indigo-600" />
                {dataset.filename}
              </h1>
              <span className="px-2.5 py-0.5 rounded-full bg-indigo-50 text-indigo-700 text-xs font-semibold uppercase">
                Text &bull; {dataset.file_type}
              </span>
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-muted mt-1.5">
              <span>Size: <strong className="text-[#101828]">{formatBytes(dataset.file_size)}</strong></span>
              <span>Total Records: <strong className="text-[#101828]">{dataset.total_records}</strong></span>
              <span>Selected Text Column: <strong className="text-indigo-700">{dataset.selected_text_column}</strong></span>
              <span>Encoding: <strong className="text-[#101828]">{dataset.detected_encoding}</strong></span>
              {dataset.has_bom && <span className="text-amber-700 font-medium">BOM Detected</span>}
            </div>
          </div>

          <button
            type="button"
            onClick={handleStartAnalysis}
            disabled={startingRun || savingCols}
            className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-[#101828] hover:bg-[#1D2939] disabled:opacity-50 text-white text-sm font-semibold transition shadow-sm shrink-0"
          >
            {startingRun ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 text-brand-400" />}
            Continue to Analysis
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {(dataset.encoding_issues?.length > 0 || malformed_samples.length > 0) && (
          <div className="rounded-2xl border border-amber-200 bg-amber-50 p-4 space-y-1.5 text-xs text-amber-900">
            <div className="font-semibold flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-700" />
              Preprocessing Diagnostics ({dataset.encoding_issues?.length || 0} encoding note(s), {dataset.malformed_records || 0} malformed record(s))
            </div>
            {dataset.encoding_issues?.map((issue, idx) => (
              <p key={idx}>• {issue.description}</p>
            ))}
            {malformed_samples.slice(0, 3).map((mal, idx) => (
              <p key={`mal-${idx}`}>• Row {mal.row_number}: {mal.error}</p>
            ))}
          </div>
        )}

        {/* Basic Text Statistics */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {statCards.map((card) => (
            <div
              key={card.label}
              className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card"
            >
              <p className="text-xs text-ink-subtle">{card.label}</p>
              <p className={`text-xl font-bold mt-1 ${card.highlight ? 'text-amber-700' : 'text-[#101828]'}`}>
                {card.value}
              </p>
            </div>
          ))}
        </div>

        {/* Column & Agent Configuration */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <h2 className="text-sm font-bold text-[#101828] flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-sky-600" />
              Configure Text Field &amp; Text Agent Settings
            </h2>
            {dataset.file_type !== 'txt' && (
              <button
                type="button"
                onClick={handleApplyColumns}
                disabled={savingCols}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] text-xs font-semibold text-[#101828] transition"
              >
                {savingCols ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />}
                Update Column Preview
              </button>
            )}
          </div>

          <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
            <div>
              <label className="block text-xs font-semibold text-[#101828] mb-1.5">Primary Text Column</label>
              {dataset.file_type === 'txt' ? (
                <div className="px-3.5 py-2 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-ink-muted">
                  text (TXT document content)
                </div>
              ) : (
                <select
                  value={textColumn}
                  onChange={(e) => setTextColumn(e.target.value)}
                  className="h-10 w-full px-3.5 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828] focus:outline-none focus:border-brand-400"
                >
                  {availableCols.map((col) => (
                    <option key={col} value={col}>{col}</option>
                  ))}
                </select>
              )}
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#101828] mb-1.5">Label Column (Optional)</label>
              {dataset.file_type === 'txt' ? (
                <div className="px-3.5 py-2 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-ink-subtle">
                  Not applicable for plain TXT
                </div>
              ) : (
                <select
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  className="h-10 w-full px-3.5 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828] focus:outline-none focus:border-brand-400"
                >
                  <option value="">None (no label column)</option>
                  {availableCols
                    .filter((col) => col !== textColumn)
                    .map((col) => (
                      <option key={col} value={col}>{col}</option>
                    ))}
                </select>
              )}
            </div>

            <div>
              <label className="block text-xs font-semibold text-[#101828] mb-1.5">Language (Spelling &amp; Grammar)</label>
              <select
                value={language}
                onChange={(e) => setLanguage(e.target.value)}
                className="h-10 w-full px-3.5 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828] focus:outline-none focus:border-brand-400"
              >
                <option value="en">English (en)</option>
                <option value="es">Spanish (es)</option>
                <option value="fr">French (fr)</option>
                <option value="de">German (de)</option>
                <option value="pt">Portuguese (pt)</option>
                <option value="it">Italian (it)</option>
                <option value="nl">Dutch (nl)</option>
              </select>
            </div>
          </div>

          <div className="grid grid-cols-1 md:grid-cols-2 gap-4 pt-3 border-t border-sky-100">
            {labelColumn && (
              <div className="md:col-span-2">
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">
                  Valid Labels for &quot;{labelColumn}&quot; (optional comma-separated allowlist)
                </label>
                <input
                  type="text"
                  value={validLabelsInput}
                  onChange={(e) => setValidLabelsInput(e.target.value)}
                  placeholder="e.g. positive, negative, neutral"
                  className="h-10 w-full px-3.5 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828] placeholder:text-ink-subtle focus:outline-none focus:border-brand-400"
                />
              </div>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between text-xs">
                <label className="text-[#101828] font-semibold">
                  Semantic Similarity Threshold ({Math.round(semanticThreshold * 100)}%)
                </label>
                <label className="inline-flex items-center gap-2 text-ink-muted cursor-pointer">
                  <input
                    type="checkbox"
                    checked={enableSemantic}
                    onChange={(e) => setEnableSemantic(e.target.checked)}
                    className="rounded border-sky-300 text-sky-600"
                  />
                  Enable Semantic Detection
                </label>
              </div>
              <input
                type="range"
                min="0.60"
                max="0.98"
                step="0.02"
                disabled={!enableSemantic}
                value={semanticThreshold}
                onChange={(e) => setSemanticThreshold(parseFloat(e.target.value))}
                className="w-full accent-[#101828]"
              />
            </div>

            <div className="flex flex-wrap items-center gap-4 text-xs text-ink-muted">
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={normalizeIgnoreCase}
                  onChange={(e) => setNormalizeIgnoreCase(e.target.checked)}
                  className="rounded border-sky-300 text-sky-600"
                />
                Normalized Dup: Ignore Case
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={normalizeStripWhitespace}
                  onChange={(e) => setNormalizeStripWhitespace(e.target.checked)}
                  className="rounded border-sky-300 text-sky-600"
                />
                Trim Whitespace
              </label>
              <label className="inline-flex items-center gap-2 cursor-pointer">
                <input
                  type="checkbox"
                  checked={normalizeStripPunctuation}
                  onChange={(e) => setNormalizeStripPunctuation(e.target.checked)}
                  className="rounded border-sky-300 text-sky-600"
                />
                Ignore Punctuation
              </label>
            </div>
          </div>
        </div>

        {/* Sample Records Table */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 shadow-card overflow-hidden">
          <div className="px-6 py-4 border-b border-sky-100 bg-[#F8FCFF] flex items-center justify-between">
            <h2 className="text-sm font-bold text-[#101828] flex items-center gap-2">
              <Database className="w-4 h-4 text-sky-600" />
              Sample Text Records (Original Text Preserved)
            </h2>
            <span className="text-xs text-ink-subtle">
              Showing {sample_records.length} of {dataset.total_records} records
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="bg-[#F5FAFF] text-ink-subtle border-b border-sky-100">
                <tr>
                  <th className="px-4 py-3 font-semibold">Record ID</th>
                  <th className="px-4 py-3 font-semibold">Row #</th>
                  <th className="px-4 py-3 font-semibold">Text Content ({dataset.selected_text_column})</th>
                  {dataset.selected_label_column && (
                    <th className="px-4 py-3 font-semibold">Label ({dataset.selected_label_column})</th>
                  )}
                  <th className="px-4 py-3 font-semibold text-right">Chars / Words</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {sample_records.map((rec) => (
                  <tr key={rec.record_id} className="hover:bg-[#F5FAFF] align-top">
                    <td className="px-4 py-3 font-mono text-sky-700 whitespace-nowrap">
                      {rec.record_id}
                    </td>
                    <td className="px-4 py-3 text-ink-muted whitespace-nowrap">
                      {rec.row_number}
                    </td>
                    <td className="px-4 py-3 text-[#101828] max-w-xl break-words">
                      {rec.is_missing ? (
                        <span className="px-2 py-0.5 rounded bg-rose-50 text-rose-700 italic">[MISSING FIELD]</span>
                      ) : rec.original_text === null ? (
                        <span className="px-2 py-0.5 rounded bg-rose-50 text-rose-700 italic">[NULL]</span>
                      ) : rec.is_empty ? (
                        <span className="px-2 py-0.5 rounded bg-amber-50 text-amber-800 italic">[EMPTY / WHITESPACE]</span>
                      ) : (
                        <span className="whitespace-pre-wrap">{rec.original_text}</span>
                      )}
                    </td>
                    {dataset.selected_label_column && (
                      <td className="px-4 py-3 text-[#101828] whitespace-nowrap">
                        {rec.label ? (
                          <span className="px-2 py-0.5 rounded bg-[#EAF6FF] text-sky-800 font-medium">
                            {rec.label}
                          </span>
                        ) : (
                          <span className="text-rose-600 italic">[missing]</span>
                        )}
                      </td>
                    )}
                    <td className="px-4 py-3 font-mono text-ink-muted text-right whitespace-nowrap">
                      {rec.char_count} / {rec.word_count}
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
