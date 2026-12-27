import React, { useEffect, useState } from 'react';
import { X } from 'lucide-react';

export default function KeepOneOccurrenceModal({
  isOpen,
  occurrences = [],
  title = 'Keep One Occurrence — Select Record to Retain',
  description = 'Choose which occurrence to preserve in the cleaned dataset. Other occurrences will be removed without altering original uploads.',
  busy = false,
  onConfirm,
  onCancel,
}) {
  const [selectedIndex, setSelectedIndex] = useState(0);

  useEffect(() => {
    setSelectedIndex(0);
  }, [isOpen, occurrences]);

  if (!isOpen || !occurrences.length) return null;

  const chosen = occurrences[selectedIndex] || occurrences[0];

  return (
    <div
      data-testid="keep-one-occurrence-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
    >
      <div className="w-full max-w-lg rounded-2xl border border-sky-200 bg-white p-6 shadow-xl space-y-4">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-bold text-[#101828]">{title}</h3>
          <button
            type="button"
            onClick={onCancel}
            className="rounded-lg p-1 text-ink-subtle hover:bg-slate-100"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <p className="text-xs text-ink-muted">{description}</p>

        <div className="space-y-2 max-h-64 overflow-y-auto">
          {occurrences.map((occ, idx) => {
            const isSelected = idx === selectedIndex;
            return (
              <label
                key={`${occ.record_id}-${occ.row_number}-${idx}`}
                className={`flex items-start gap-3 rounded-xl border p-3 text-xs cursor-pointer transition ${
                  isSelected
                    ? 'border-indigo-400 bg-indigo-50/70'
                    : 'border-sky-100 bg-[#F8FCFF] hover:bg-[#EAF6FF]'
                }`}
              >
                <input
                  type="radio"
                  name="shared-keep-one-occurrence"
                  checked={isSelected}
                  onChange={() => setSelectedIndex(idx)}
                  className="mt-0.5"
                />
                <div className="min-w-0 flex-1">
                  <p className="font-semibold text-[#101828]">
                    {occ.row_number ? `Row ${occ.row_number} ` : ''}({occ.record_id})
                    {occ.is_first ? ' • Original (1st)' : ' • Duplicate Copy'}
                  </p>
                  <p className="mt-1 text-ink-muted break-words">{occ.preview || occ.record_id}</p>
                </div>
                <span
                  className={`shrink-0 rounded-full px-2 py-0.5 text-[10px] font-bold uppercase ${
                    isSelected ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-700'
                  }`}
                >
                  {isSelected ? 'Retain' : 'Remove'}
                </span>
              </label>
            );
          })}
        </div>

        <div className="flex items-center justify-end gap-2 border-t border-sky-100 pt-3">
          <button
            type="button"
            onClick={onCancel}
            className="rounded-xl border border-slate-200 bg-white px-4 py-2 text-xs font-semibold text-slate-700"
          >
            Cancel
          </button>
          <button
            type="button"
            disabled={busy}
            onClick={() => onConfirm?.(chosen)}
            className="rounded-xl bg-[#101828] px-4 py-2 text-xs font-semibold text-white hover:bg-[#1D2939] disabled:opacity-50"
          >
            Confirm Keep {chosen?.row_number ? `Row ${chosen.row_number}` : chosen?.record_id}
          </button>
        </div>
      </div>
    </div>
  );
}
