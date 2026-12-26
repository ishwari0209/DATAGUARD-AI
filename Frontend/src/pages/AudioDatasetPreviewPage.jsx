import { useEffect, useRef, useState } from 'react';
import { Link, useNavigate, useParams } from 'react-router-dom';
import {
  AlertTriangle,
  ArrowLeft,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Layers,
  Loader2,
  Pause,
  Play,
  SlidersHorizontal,
  Volume2,
} from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';
import {
  configureAudioMultimodalColumns,
  fetchAuthorizedAudioBlobUrl,
  previewAudioDataset,
  startAudioAnalysis,
} from '../services/audioDatasetService';
import { extractApiError } from '../services/api';
import { formatBytes } from '../utils/formatters';

export default function AudioDatasetPreviewPage() {
  const { id } = useParams();
  const navigate = useNavigate();
  const audioPlayerRef = useRef(null);

  const [preview, setPreview] = useState(null);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(true);
  const [savingCols, setSavingCols] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState('');

  const [playingId, setPlayingId] = useState(null);
  const [activeAudioUrl, setActiveAudioUrl] = useState(null);

  const [audioColumn, setAudioColumn] = useState('');
  const [transcriptColumn, setTranscriptColumn] = useState('');
  const [speakerColumn, setSpeakerColumn] = useState('');
  const [labelColumn, setLabelColumn] = useState('');
  const [validLabelsInput, setValidLabelsInput] = useState('');

  const [silenceThreshold, setSilenceThreshold] = useState(85);
  const [clippingThreshold, setClippingThreshold] = useState(0.5);
  const [minRmsDb, setMinRmsDb] = useState(-38);
  const [nearSimPercent, setNearSimPercent] = useState(90);
  const [targetSampleRate, setTargetSampleRate] = useState('');
  const [targetChannels, setTargetChannels] = useState('');
  const [targetFormat, setTargetFormat] = useState('');

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        setLoading(true);
        setError('');
        const data = await previewAudioDataset(id, page, 24);
        if (!active) return;
        setPreview(data);
        setAudioColumn(data.dataset?.selected_audio_column || '');
        setTranscriptColumn(data.dataset?.selected_transcript_column || '');
        setSpeakerColumn(data.dataset?.selected_speaker_column || '');
        setLabelColumn(data.dataset?.selected_label_column || '');
      } catch (err) {
        if (active) setError(extractApiError(err, 'Failed to load audio dataset preview.'));
      } finally {
        if (active) setLoading(false);
      }
    };
    load();
    return () => {
      active = false;
    };
  }, [id, page]);

  useEffect(() => {
    return () => {
      if (activeAudioUrl) URL.revokeObjectURL(activeAudioUrl);
    };
  }, [activeAudioUrl]);

  const handleTogglePlay = async (recordId) => {
    if (playingId === recordId) {
      audioPlayerRef.current?.pause();
      setPlayingId(null);
      return;
    }
    try {
      const blobUrl = await fetchAuthorizedAudioBlobUrl(id, recordId);
      if (activeAudioUrl) URL.revokeObjectURL(activeAudioUrl);
      setActiveAudioUrl(blobUrl);
      setPlayingId(recordId);
      setTimeout(() => {
        audioPlayerRef.current?.play().catch(() => {});
      }, 40);
    } catch (err) {
      setError(extractApiError(err, 'Unable to stream audio recording.'));
    }
  };

  const handleSaveColumns = async () => {
    try {
      setSavingCols(true);
      setError('');
      const updated = await configureAudioMultimodalColumns(id, {
        selectedAudioColumn: audioColumn || null,
        selectedTranscriptColumn: transcriptColumn || '',
        selectedSpeakerColumn: speakerColumn || '',
        selectedLabelColumn: labelColumn || '',
      });
      setPreview(updated);
    } catch (err) {
      setError(extractApiError(err, 'Failed to update audio multimodal columns.'));
    } finally {
      setSavingCols(false);
    }
  };

  const handleStartAnalysis = async () => {
    try {
      setStarting(true);
      setError('');
      const validLabels = validLabelsInput
        .split(',')
        .map((s) => s.trim())
        .filter(Boolean);

      const cfg = {
        audio_column: audioColumn || undefined,
        transcript_column: transcriptColumn || '',
        speaker_column: speakerColumn || '',
        label_column: labelColumn || '',
        valid_labels: validLabels,
        silence_threshold_pct: Number(silenceThreshold),
        clipping_threshold_pct: Number(clippingThreshold),
        min_rms_db: Number(minRmsDb),
        near_duplicate_threshold: Math.min(0.99, Math.max(0.5, Number(nearSimPercent) / 100)),
      };
      if (targetSampleRate) cfg.target_sample_rate = Number(targetSampleRate);
      if (targetChannels) cfg.target_channels = Number(targetChannels);
      if (targetFormat) cfg.target_format = targetFormat;

      const run = await startAudioAnalysis(id, cfg);
      navigate(`/audio-analysis/${run.id}`);
    } catch (err) {
      setError(extractApiError(err, 'Failed to start audio quality analysis.'));
      setStarting(false);
    }
  };

  if (loading && !preview) {
    return (
      <DashboardLayout>
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-16 flex items-center justify-center gap-3 text-ink-muted shadow-card">
          <Loader2 className="w-5 h-5 animate-spin text-sky-600" />
          <span>Loading audio dataset preview &amp; acoustic metadata...</span>
        </div>
      </DashboardLayout>
    );
  }

  if (!preview) {
    return (
      <DashboardLayout>
        <div className="space-y-4">
          <Link to="/datasets" className="inline-flex items-center gap-1.5 text-xs font-semibold text-sky-700">
            <ArrowLeft className="w-3.5 h-3.5" />
            Back to Datasets
          </Link>
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-5 text-sm text-rose-700">
            {error || 'Audio dataset could not be loaded.'}
          </div>
        </div>
      </DashboardLayout>
    );
  }

  const { dataset, records = [], total_pages = 1, total_records = 0 } = preview;
  const isMultimodal = dataset.dataset_mode === 'multimodal';
  const stats = dataset.audio_stats || {};
  const availableCols = dataset.available_columns || [];

  const statCards = [
    { label: 'Total Records', value: dataset.total_records },
    { label: 'Readable Audio', value: stats.readable_audio_files ?? 0 },
    {
      label: 'Corrupted Audio',
      value: dataset.corrupted_audio_files ?? 0,
      highlight: (dataset.corrupted_audio_files ?? 0) > 0,
    },
    {
      label: 'Missing Audio',
      value: dataset.missing_audio_files ?? 0,
      highlight: (dataset.missing_audio_files ?? 0) > 0,
    },
    { label: 'Dominant Format', value: stats.dominant_format || 'Mixed' },
    {
      label: 'Total / Avg Duration',
      value: `${stats.total_duration_seconds ?? 0}s / ${stats.avg_duration_seconds ?? 0}s`,
    },
  ];

  return (
    <DashboardLayout>
      <PageTransition className="space-y-6">
        <audio
          ref={audioPlayerRef}
          src={activeAudioUrl || undefined}
          onEnded={() => setPlayingId(null)}
          className="hidden"
        />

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
                {isMultimodal ? (
                  <Layers className="w-6 h-6 text-violet-600" />
                ) : (
                  <Volume2 className="w-6 h-6 text-amber-600" />
                )}
                {dataset.filename}
              </h1>
              <span
                className={`px-2.5 py-0.5 rounded-full text-xs font-semibold uppercase ${
                  isMultimodal ? 'bg-violet-50 text-violet-700' : 'bg-amber-50 text-amber-800'
                }`}
              >
                {dataset.dataset_mode} &bull; {dataset.file_type}
              </span>
            </div>
            <div className="flex flex-wrap gap-x-5 gap-y-1 text-xs text-ink-muted mt-1.5">
              <span>Size: <strong className="text-[#101828]">{formatBytes(dataset.file_size)}</strong></span>
              <span>Audio Files: <strong className="text-[#101828]">{dataset.total_audio_files}</strong></span>
              <span>Sample Rate: <strong className="text-[#101828]">{stats.dominant_sample_rate ? `${stats.dominant_sample_rate} Hz` : 'Mixed'}</strong></span>
              {dataset.metadata_filename && (
                <span>Metadata: <strong className="text-[#101828]">{dataset.metadata_filename}</strong></span>
              )}
              {dataset.latest_run_id && (
                <Link to={`/audio-analysis/${dataset.latest_run_id}`} className="font-semibold text-sky-700 hover:underline">
                  View Latest Analysis Run #{dataset.latest_run_id}
                </Link>
              )}
            </div>
          </div>

          <button
            type="button"
            onClick={handleStartAnalysis}
            disabled={starting || savingCols}
            className="inline-flex items-center justify-center gap-2 px-5 py-3 rounded-xl bg-[#101828] hover:bg-[#1D2939] disabled:opacity-50 text-white text-sm font-semibold transition shadow-sm shrink-0"
          >
            {starting ? <Loader2 className="w-4 h-4 animate-spin" /> : <Play className="w-4 h-4 text-brand-400" />}
            Start {isMultimodal ? 'Multimodal Audio' : 'Audio'} Analysis
          </button>
        </div>

        {error && (
          <div className="rounded-xl border border-rose-200 bg-rose-50 p-4 text-xs text-rose-700 flex items-center gap-2.5">
            <AlertTriangle className="w-4 h-4 shrink-0" />
            <span>{error}</span>
          </div>
        )}

        {/* Stats Grid */}
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-3">
          {statCards.map((card) => (
            <div key={card.label} className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
              <p className="text-xs text-ink-subtle">{card.label}</p>
              <p className={`text-lg font-bold mt-1 ${card.highlight ? 'text-rose-700' : 'text-[#101828]'}`}>
                {card.value}
              </p>
            </div>
          ))}
        </div>

        {/* Configuration Card */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card space-y-5">
          <div className="flex items-center justify-between gap-4 flex-wrap">
            <h2 className="text-sm font-bold text-[#101828] flex items-center gap-2">
              <SlidersHorizontal className="w-4 h-4 text-sky-600" />
              Configure Audio Quality Agent Parameters
            </h2>
            {isMultimodal && availableCols.length > 0 && (
              <button
                type="button"
                onClick={handleSaveColumns}
                disabled={savingCols}
                className="inline-flex items-center gap-1.5 px-3.5 py-1.5 rounded-xl border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] text-xs font-semibold text-[#101828]"
              >
                {savingCols ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />}
                Update Column Mapping
              </button>
            )}
          </div>

          {isMultimodal && availableCols.length > 0 && (
            <div className="grid grid-cols-1 md:grid-cols-4 gap-4 pb-4 border-b border-sky-100">
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Audio Reference Column</label>
                <select
                  value={audioColumn}
                  onChange={(e) => setAudioColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  {availableCols.map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Transcript Column (Optional)</label>
                <select
                  value={transcriptColumn}
                  onChange={(e) => setTranscriptColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  <option value="">None</option>
                  {availableCols.filter((c) => c !== audioColumn).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Speaker Column (Optional)</label>
                <select
                  value={speakerColumn}
                  onChange={(e) => setSpeakerColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  <option value="">None</option>
                  {availableCols.filter((c) => c !== audioColumn && c !== transcriptColumn).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="block text-xs font-semibold text-[#101828] mb-1.5">Label Column (Optional)</label>
                <select
                  value={labelColumn}
                  onChange={(e) => setLabelColumn(e.target.value)}
                  className="h-10 w-full px-3 rounded-xl bg-[#F5FAFF] border border-sky-200 text-sm text-[#101828]"
                >
                  <option value="">None</option>
                  {availableCols.filter((c) => c !== audioColumn && c !== transcriptColumn).map((c) => (
                    <option key={c} value={c}>{c}</option>
                  ))}
                </select>
              </div>
            </div>
          )}

          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs">
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Silence Threshold (%)</label>
              <input
                type="number"
                min="10"
                max="100"
                value={silenceThreshold}
                onChange={(e) => setSilenceThreshold(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Clipping Threshold (%)</label>
              <input
                type="number"
                min="0.01"
                max="50"
                step="0.1"
                value={clippingThreshold}
                onChange={(e) => setClippingThreshold(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Min RMS Volume (dBFS)</label>
              <input
                type="number"
                min="-90"
                max="-5"
                value={minRmsDb}
                onChange={(e) => setMinRmsDb(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Near-Dup DSP Threshold (%)</label>
              <input
                type="number"
                min="50"
                max="99"
                step="1"
                value={nearSimPercent}
                onChange={(e) => setNearSimPercent(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              />
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Target Sample Rate (optional)</label>
              <select
                value={targetSampleRate}
                onChange={(e) => setTargetSampleRate(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              >
                <option value="">Auto (Dominant)</option>
                <option value="16000">16000 Hz</option>
                <option value="22050">22050 Hz</option>
                <option value="44100">44100 Hz</option>
                <option value="48000">48000 Hz</option>
              </select>
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Target Channels (optional)</label>
              <select
                value={targetChannels}
                onChange={(e) => setTargetChannels(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              >
                <option value="">Auto (Dominant)</option>
                <option value="1">Mono (1 ch)</option>
                <option value="2">Stereo (2 ch)</option>
              </select>
            </div>
            <div>
              <label className="block font-semibold text-[#101828] mb-1">Target Format (optional)</label>
              <select
                value={targetFormat}
                onChange={(e) => setTargetFormat(e.target.value)}
                className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
              >
                <option value="">Auto (Dominant)</option>
                <option value="WAV">WAV</option>
                <option value="FLAC">FLAC</option>
                <option value="MP3">MP3</option>
                <option value="OGG">OGG</option>
              </select>
            </div>
            {labelColumn && (
              <div>
                <label className="block font-semibold text-[#101828] mb-1">Valid Labels Allowlist</label>
                <input
                  type="text"
                  value={validLabelsInput}
                  onChange={(e) => setValidLabelsInput(e.target.value)}
                  placeholder="e.g. speech, music, noise"
                  className="h-9 w-full rounded-xl border border-sky-200 bg-[#F5FAFF] px-3 text-sm"
                />
              </div>
            )}
          </div>
        </div>

        {/* Audio Records Preview Table */}
        <div className="rounded-2xl border border-sky-200/80 bg-white/95 shadow-card overflow-hidden">
          <div className="border-b border-sky-100 bg-[#F8FCFF] px-6 py-4 flex items-center justify-between">
            <h2 className="text-sm font-bold text-[#101828]">
              Audio Recordings Preview ({total_records} total)
            </h2>
            <div className="flex items-center gap-2 text-xs">
              <button
                type="button"
                disabled={page <= 1}
                onClick={() => setPage((p) => Math.max(1, p - 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1 disabled:opacity-40"
              >
                <ChevronLeft className="w-3.5 h-3.5" />
                Prev
              </button>
              <span className="font-mono text-ink-muted">
                {page} / {total_pages}
              </span>
              <button
                type="button"
                disabled={page >= total_pages}
                onClick={() => setPage((p) => Math.min(total_pages, p + 1))}
                className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-white px-2.5 py-1 disabled:opacity-40"
              >
                Next
                <ChevronRight className="w-3.5 h-3.5" />
              </button>
            </div>
          </div>
          <div className="overflow-x-auto">
            <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
              <thead className="bg-[#F5FAFF] text-ink-subtle">
                <tr>
                  <th className="px-4 py-3 font-semibold">Row</th>
                  <th className="px-4 py-3 font-semibold">Recording</th>
                  <th className="px-4 py-3 font-semibold">Format / Stream</th>
                  <th className="px-4 py-3 font-semibold">Duration</th>
                  <th className="px-4 py-3 font-semibold">RMS / Silence / Clip</th>
                  {isMultimodal && <th className="px-4 py-3 font-semibold">Transcript / Speaker</th>}
                  <th className="px-4 py-3 font-semibold">Status</th>
                  <th className="px-4 py-3 text-right font-semibold">Play</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100 bg-white">
                {records.map((rec) => (
                  <tr key={rec.record_id} className="hover:bg-[#F5FAFF]">
                    <td className="px-4 py-3 font-mono text-ink-subtle">{rec.row_number}</td>
                    <td className="px-4 py-3 max-w-xs">
                      <p className="font-semibold text-[#101828] truncate" title={rec.source_url || rec.relative_path || rec.filename}>
                        {rec.relative_path || rec.source_url || rec.filename}
                      </p>
                      <p className="text-[11px] font-mono text-ink-subtle">{rec.record_id}</p>
                    </td>
                    <td className="px-4 py-3 whitespace-nowrap text-ink-muted">
                      {rec.detected_format || rec.declared_extension?.toUpperCase() || '—'} &bull;{' '}
                      {rec.sample_rate ? `${rec.sample_rate} Hz` : '—'} &bull;{' '}
                      {rec.channels ? `${rec.channels}ch` : '—'}
                    </td>
                    <td className="px-4 py-3 font-mono whitespace-nowrap text-[#101828]">
                      {rec.duration_seconds !== null && rec.duration_seconds !== undefined
                        ? `${Number(rec.duration_seconds).toFixed(2)}s`
                        : '—'}
                    </td>
                    <td className="px-4 py-3 font-mono whitespace-nowrap text-[11px] text-ink-muted">
                      {rec.rms_volume_db !== null && rec.rms_volume_db !== undefined ? `${rec.rms_volume_db} dB` : '—'} /{' '}
                      {rec.silence_pct !== null && rec.silence_pct !== undefined ? `${rec.silence_pct}%` : '—'} /{' '}
                      {rec.clipping_pct !== null && rec.clipping_pct !== undefined ? `${rec.clipping_pct}%` : '—'}
                    </td>
                    {isMultimodal && (
                      <td className="px-4 py-3 max-w-xs">
                        <p className="truncate text-[#101828]" title={rec.transcript || ''}>
                          {rec.transcript || <span className="italic text-ink-subtle">no transcript</span>}
                        </p>
                        {rec.speaker_id && (
                          <p className="text-[11px] text-ink-subtle">Speaker: {rec.speaker_id}</p>
                        )}
                      </td>
                    )}
                    <td className="px-4 py-3 whitespace-nowrap">
                      {rec.audio_exists && rec.is_readable && !rec.is_corrupted ? (
                        <span className="inline-flex rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
                          Readable
                        </span>
                      ) : (
                        <span className="inline-flex rounded-full bg-rose-50 px-2.5 py-0.5 text-[11px] font-semibold text-rose-700">
                          {rec.audio_exists ? 'Corrupted' : 'Missing'}
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-right">
                      {rec.audio_exists && rec.is_readable && !rec.is_corrupted && rec.relative_path && (
                        <button
                          type="button"
                          onClick={() => handleTogglePlay(rec.record_id)}
                          className="inline-flex items-center gap-1 rounded-lg border border-sky-200 bg-[#F5FAFF] hover:bg-[#EAF6FF] px-2.5 py-1 text-[11px] font-semibold text-sky-800"
                        >
                          {playingId === rec.record_id ? (
                            <>
                              <Pause className="w-3 h-3" /> Pause
                            </>
                          ) : (
                            <>
                              <Play className="w-3 h-3" /> Play
                            </>
                          )}
                        </button>
                      )}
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
