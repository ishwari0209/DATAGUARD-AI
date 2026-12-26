import { BarChart3, CheckCircle2, Disc, PieChart as PieIcon, ShieldAlert } from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

const FORMAT_COLORS = ['#0284C7', '#10B981', '#6366F1', '#F59E0B', '#EC4899', '#14B8A6'];
const SEVERITY_COLORS = {
  High: '#E11D48',
  Medium: '#D97706',
  Low: '#0284C7',
};
const CORRECTION_COLORS = {
  Pending: '#D97706',
  Approved: '#0284C7',
  Applied: '#059669',
  Rejected: '#E11D48',
};

export default function AudioChartsSection({ overview, audioStats, suggestionCounts }) {
  if (!overview) return null;

  const formatsMap = audioStats?.formats || {};
  const formatData = Object.entries(formatsMap).map(([name, count]) => ({
    name,
    count: Number(count || 0),
  }));
  if (formatData.length === 0 && overview.dominant_format) {
    formatData.push({ name: overview.dominant_format, count: overview.readable_audio_files || 0 });
  }

  const categoryData = [
    { name: 'Missing/Corrupt', count: Number(overview.missing_audio_count || 0) },
    { name: 'Duplicates', count: Number(overview.duplicate_audio_count || 0) },
    { name: 'Signal Quality', count: Number(overview.audio_signal_count || 0) },
    { name: 'Metadata/Fmt', count: Number(overview.audio_metadata_count || 0) },
  ];
  if ((overview.text_metadata_count || 0) > 0 || (overview.tabular_metadata_count || 0) > 0) {
    categoryData.push(
      { name: 'Transcripts', count: Number(overview.text_metadata_count || 0) },
      { name: 'Tabular Meta', count: Number(overview.tabular_metadata_count || 0) }
    );
  }

  const typeCounts = overview.issue_type_counts || {};
  const qualityDistData = [
    { name: 'Healthy Clips', count: Number(overview.healthy_records || 0), fill: '#10B981' },
    { name: 'Silence', count: Number(typeCounts.excessive_silence || 0), fill: '#6366F1' },
    { name: 'Clipping/Dist.', count: Number((typeCounts.audio_clipping || 0) + (typeCounts.distortion_detected || 0)), fill: '#E11D48' },
    { name: 'Volume', count: Number((typeCounts.abnormal_low_volume || 0) + (typeCounts.abnormal_high_volume || 0)), fill: '#F59E0B' },
    { name: 'Noise', count: Number(typeCounts.high_background_noise || 0), fill: '#8B5CF6' },
    { name: 'Missing/Corrupt', count: Number(overview.missing_audio_count || 0), fill: '#EF4444' },
  ].filter((d) => d.count > 0 || d.name === 'Healthy Clips');

  const sevCounts = overview.severity_counts || {};
  const severityData = [
    { name: 'High', value: Number(sevCounts.high || 0) },
    { name: 'Medium', value: Number(sevCounts.medium || 0) },
    { name: 'Low', value: Number(sevCounts.low || 0) },
  ].filter((d) => d.value > 0);

  const corrData = [
    { name: 'Pending', count: Number(suggestionCounts?.pending || 0) },
    { name: 'Approved', count: Number(suggestionCounts?.approved || 0) },
    { name: 'Applied', count: Number(suggestionCounts?.applied || 0) },
    { name: 'Rejected', count: Number(suggestionCounts?.rejected || 0) },
  ];

  const totalSuggs = Number(suggestionCounts?.total || 0);
  const resolvedPct =
    totalSuggs > 0
      ? Math.round(((Number(suggestionCounts?.applied || 0) + Number(suggestionCounts?.rejected || 0)) / totalSuggs) * 100)
      : 100;

  return (
    <section
      aria-label="Audio Quality & Correction Visualizations"
      data-testid="audio-charts-section"
      className="grid grid-cols-1 lg:grid-cols-2 gap-5"
    >
      {/* 1. Audio Quality Distribution + Severity */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#101828] flex items-center gap-2">
            <ShieldAlert className="h-4 w-4 text-sky-600" />
            Audio Quality Distribution
          </h3>
          <div className="flex items-center gap-1.5 text-[11px] font-semibold">
            {severityData.map((s) => (
              <span
                key={s.name}
                className="rounded-full px-2 py-0.5 text-white"
                style={{ backgroundColor: SEVERITY_COLORS[s.name] }}
              >
                {s.name}: {s.value}
              </span>
            ))}
          </div>
        </div>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={qualityDistData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475467' }} />
              <Tooltip />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {qualityDistData.map((entry) => (
                  <Cell key={entry.name} fill={entry.fill} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 2. Issue Categories */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#101828] flex items-center gap-2">
            <BarChart3 className="h-4 w-4 text-indigo-600" />
            Issue Categories
          </h3>
          <span className="text-[11px] text-ink-muted">
            Total Issues: <strong className="text-[#101828]">{overview.total_issues ?? 0}</strong>
          </span>
        </div>
        <div className="h-56 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={categoryData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475467' }} />
              <Tooltip />
              <Bar dataKey="count" fill="#4F46E5" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* 3. Audio Formats */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#101828] flex items-center gap-2">
            <Disc className="h-4 w-4 text-emerald-600" />
            Audio Formats &amp; Stream Specs
          </h3>
          <span className="text-[11px] text-ink-muted">
            Avg Duration: <strong className="text-[#101828]">{audioStats?.avg_duration_seconds ?? 0}s</strong>
          </span>
        </div>
        {formatData.length === 0 ? (
          <div className="h-56 flex items-center justify-center text-xs text-ink-subtle">
            No readable audio format metrics available.
          </div>
        ) : (
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 items-center">
            <div className="h-52 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <PieChart>
                  <Pie
                    data={formatData}
                    dataKey="count"
                    nameKey="name"
                    cx="50%"
                    cy="50%"
                    innerRadius={42}
                    outerRadius={72}
                    paddingAngle={3}
                  >
                    {formatData.map((entry, idx) => (
                      <Cell key={entry.name} fill={FORMAT_COLORS[idx % FORMAT_COLORS.length]} />
                    ))}
                  </Pie>
                  <Tooltip />
                </PieChart>
              </ResponsiveContainer>
            </div>
            <div className="space-y-2 text-xs">
              {formatData.map((entry, idx) => (
                <div
                  key={entry.name}
                  className="flex items-center justify-between rounded-xl border border-sky-100 bg-[#F8FCFF] px-3 py-2"
                >
                  <span className="inline-flex items-center gap-2 font-semibold text-[#101828]">
                    <span
                      className="h-2.5 w-2.5 rounded-full"
                      style={{ backgroundColor: FORMAT_COLORS[idx % FORMAT_COLORS.length] }}
                    />
                    {entry.name}
                  </span>
                  <span className="font-mono font-bold text-sky-700">{entry.count} file(s)</span>
                </div>
              ))}
              <div className="rounded-xl border border-sky-100 bg-[#F8FCFF] px-3 py-2 text-[11px] text-ink-muted">
                Total Duration: <strong className="text-[#101828]">{audioStats?.total_duration_seconds ?? 0}s</strong> &bull;
                Sample Rate: <strong className="text-[#101828]">{overview.dominant_sample_rate ? `${overview.dominant_sample_rate} Hz` : 'Varied'}</strong>
              </div>
            </div>
          </div>
        )}
      </div>

      {/* 4. Correction Statistics & Progress */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card space-y-3">
        <div className="flex items-center justify-between gap-2">
          <h3 className="text-sm font-bold text-[#101828] flex items-center gap-2">
            <CheckCircle2 className="h-4 w-4 text-emerald-600" />
            Correction Statistics &amp; Progress
          </h3>
          <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-semibold text-emerald-700">
            <PieIcon className="h-3 w-3" />
            {resolvedPct}% Reviewed/Applied
          </span>
        </div>
        <div className="w-full h-2 rounded-full bg-slate-100 overflow-hidden">
          <div
            className="h-full bg-emerald-500 transition-all"
            style={{ width: `${Math.min(100, Math.max(0, resolvedPct))}%` }}
          />
        </div>
        <div className="h-48 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={corrData} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" />
              <XAxis dataKey="name" tick={{ fontSize: 11, fill: '#475467' }} />
              <YAxis allowDecimals={false} tick={{ fontSize: 11, fill: '#475467' }} />
              <Tooltip />
              <Bar dataKey="count" radius={[4, 4, 0, 0]}>
                {corrData.map((entry) => (
                  <Cell key={entry.name} fill={CORRECTION_COLORS[entry.name] || '#0284C7'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </section>
  );
}
