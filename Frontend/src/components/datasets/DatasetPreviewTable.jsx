import React from 'react';
import { Columns3, FileSpreadsheet, Rows3, Calendar, HardDrive, CheckCircle2 } from 'lucide-react';
import { formatBytes, formatDateTime, formatNumber } from '../../utils/formatters';

const DTYPE_BADGE_MAP = {
  Integer: 'bg-[#EAF6FF] text-sky-700 ring-sky-200',
  Decimal: 'bg-indigo-50 text-indigo-700 ring-indigo-200',
  Boolean: 'bg-amber-50 text-amber-700 ring-amber-200',
  Datetime: 'bg-violet-50 text-violet-700 ring-violet-200',
  Category: 'bg-emerald-50 text-emerald-700 ring-emerald-200',
  Text: 'bg-slate-100 text-slate-700 ring-slate-200',
};

const DELIMITER_DISPLAY = {
  ',': 'Comma (,)',
  ';': 'Semicolon (;)',
  '\t': 'Tab (\\t)',
  '|': 'Pipe (|)',
};

export default function DatasetPreviewTable({
  dataset,
  columns = [],
  rows = [],
  previewRowCount,
  showMetadataBanner = true,
  csvDelimiter,
  csvDelimiterLabel,
}) {
  const shownRows = previewRowCount ?? rows.length;
  const effectiveDelimiter = csvDelimiter || dataset?.csv_delimiter || null;
  const effectiveDelimiterLabel =
    csvDelimiterLabel ||
    (effectiveDelimiter ? DELIMITER_DISPLAY[effectiveDelimiter] || effectiveDelimiter : null);

  return (
    <div className="space-y-5">
      {showMetadataBanner && dataset && (
        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2 lg:grid-cols-5">
          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-subtle">
              <FileSpreadsheet className="h-3.5 w-3.5 text-sky-600" />
              Dataset Name
            </div>
            <p className="mt-1.5 truncate text-sm font-semibold text-[#101828]" title={dataset.filename}>
              {dataset.filename}
            </p>
            <span className="mt-1.5 inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2 py-0.5 text-[11px] font-medium text-emerald-700">
              <CheckCircle2 className="h-3 w-3" />
              {dataset.upload_status || 'validated'}
            </span>
          </div>

          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-subtle">
              <HardDrive className="h-3.5 w-3.5 text-sky-600" />
              File Size
            </div>
            <p className="mt-1.5 text-sm font-semibold text-[#101828]">
              {formatBytes(dataset.file_size)}
            </p>
            <p className="mt-0.5 text-xs uppercase text-ink-subtle">
              {dataset.file_type} format
              {effectiveDelimiterLabel ? ` • ${effectiveDelimiterLabel}` : ''}
            </p>
          </div>

          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-subtle">
              <Rows3 className="h-3.5 w-3.5 text-sky-600" />
              Total Rows
            </div>
            <p className="mt-1.5 text-sm font-semibold text-[#101828]">
              {formatNumber(dataset.total_rows)}
            </p>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Showing first {shownRows}
            </p>
          </div>

          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-subtle">
              <Columns3 className="h-3.5 w-3.5 text-sky-600" />
              Total Columns
            </div>
            <p className="mt-1.5 text-sm font-semibold text-[#101828]">
              {formatNumber(dataset.total_columns)}
            </p>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Schema detected
            </p>
          </div>

          <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-4 shadow-card">
            <div className="flex items-center gap-2 text-xs font-medium text-ink-subtle">
              <Calendar className="h-3.5 w-3.5 text-sky-600" />
              Upload Date
            </div>
            <p className="mt-1.5 text-sm font-semibold text-[#101828]">
              {formatDateTime(dataset.created_at)}
            </p>
            <p className="mt-0.5 text-xs text-ink-subtle">UTC synced</p>
          </div>
        </div>
      )}

      {/* Column Schema Pills */}
      <div className="rounded-2xl border border-sky-200/80 bg-white/95 p-5 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-sm font-semibold text-[#101828]">
              Detected Columns &amp; Data Types
            </h3>
            <p className="mt-0.5 text-xs text-ink-subtle">
              Automatically inferred via Pandas without modifying source values.
            </p>
          </div>
          <span className="rounded-full border border-sky-200 bg-[#EAF6FF] px-3 py-1 text-xs font-semibold text-sky-700">
            {columns.length} {columns.length === 1 ? 'column' : 'columns'}
          </span>
        </div>

        <div className="mt-4 flex flex-wrap gap-2">
          {columns.map((col) => {
            const badgeClass =
              DTYPE_BADGE_MAP[col.dtype] || DTYPE_BADGE_MAP.Text;
            return (
              <div
                key={col.name}
                className="inline-flex items-center gap-2 rounded-xl border border-sky-200/80 bg-[#F6FBFF] px-3 py-1.5 text-xs"
              >
                <span className="font-mono font-medium text-[#101828]">
                  {col.name}
                </span>
                <span
                  className={`rounded-md px-1.5 py-0.5 text-[10px] font-semibold ring-1 ring-inset ${badgeClass}`}
                  title={`Pandas dtype: ${col.pandas_dtype}`}
                >
                  {col.dtype}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      {/* Horizontally Scrollable Data Preview */}
      <div className="overflow-hidden rounded-2xl border border-sky-200/80 bg-white/95 shadow-card">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 bg-[#F8FCFF] px-5 py-4">
          <div>
            <h3 className="text-sm font-semibold text-[#101828]">
              Dataset Sample Preview
            </h3>
            <p className="text-xs text-ink-subtle">
              Displaying {shownRows} of {formatNumber(dataset?.total_rows ?? shownRows)} rows
              {effectiveDelimiterLabel ? ` • Delimiter: ${effectiveDelimiterLabel}` : ''}
            </p>
          </div>
          <span className="text-xs font-medium text-sky-700">
            Scroll horizontally to inspect all columns &rarr;
          </span>
        </div>

        <div className="custom-scrollbar w-full overflow-x-auto">
          <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
            <thead className="bg-[#F5FAFF]">
              <tr>
                <th className="sticky left-0 z-10 border-r border-sky-200/80 bg-[#F5FAFF] px-3.5 py-3 font-semibold text-ink-subtle">
                  #
                </th>
                {columns.map((col) => (
                  <th
                    key={col.name}
                    className="whitespace-nowrap px-4 py-3 font-semibold text-[#101828]"
                  >
                    <div className="flex items-center gap-1.5">
                      <span>{col.name}</span>
                      <span className="rounded bg-[#EAF6FF] px-1.5 py-0.5 font-mono text-[10px] font-medium text-sky-700">
                        {col.dtype}
                      </span>
                    </div>
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100 bg-white">
              {rows.length === 0 ? (
                <tr>
                  <td
                    colSpan={columns.length + 1}
                    className="px-4 py-8 text-center text-sm text-ink-subtle"
                  >
                    No preview rows available.
                  </td>
                </tr>
              ) : (
                rows.map((row, idx) => (
                  <tr
                    key={idx}
                    className="transition-colors hover:bg-[#F5FAFF]"
                  >
                    <td className="sticky left-0 z-10 border-r border-sky-100 bg-white px-3.5 py-2.5 font-mono text-[11px] text-ink-subtle">
                      {idx + 1}
                    </td>
                    {columns.map((col) => {
                      const val = row[col.name];
                      const isNull = val === null || val === undefined || val === '';
                      return (
                        <td
                          key={col.name}
                          className="max-w-[260px] truncate whitespace-nowrap px-4 py-2.5 text-ink-muted"
                          title={isNull ? 'Empty / Null' : String(val)}
                        >
                          {isNull ? (
                            <span className="inline-flex rounded bg-slate-100 px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
                              null
                            </span>
                          ) : (
                            String(val)
                          )}
                        </td>
                      );
                    })}
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
