import React from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertTriangle, X } from 'lucide-react';

export default function ConfirmModal({
  isOpen,
  title = 'Confirm Action',
  description,
  confirmLabel = 'Delete',
  cancelLabel = 'Cancel',
  variant = 'danger',
  loading = false,
  onConfirm,
  onCancel,
}) {
  const iconCls =
    variant === 'teal'
      ? 'bg-teal-50 text-teal-700 ring-teal-200/70'
      : variant === 'primary'
        ? 'bg-[#EAF6FF] text-sky-700 ring-sky-200/70'
        : variant === 'slate'
          ? 'bg-slate-100 text-slate-700 ring-slate-200'
          : 'bg-rose-50 text-rose-600 ring-rose-200/70';

  const confirmBtnCls =
    variant === 'teal'
      ? 'bg-teal-600 hover:bg-teal-700'
      : variant === 'primary'
        ? 'bg-[#101828] hover:bg-[#1D2939]'
        : variant === 'slate'
          ? 'bg-slate-700 hover:bg-slate-800'
          : 'bg-rose-600 hover:bg-rose-700';
  return (
    <AnimatePresence>
      {isOpen && (
        <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            transition={{ duration: 0.18 }}
            onClick={loading ? undefined : onCancel}
            className="fixed inset-0 bg-[#101828]/40 backdrop-blur-[3px]"
          />

          <motion.div
            initial={{ opacity: 0, scale: 0.95, y: 8 }}
            animate={{ opacity: 1, scale: 1, y: 0 }}
            exit={{ opacity: 0, scale: 0.96, y: 8 }}
            transition={{ duration: 0.2, ease: [0.22, 1, 0.36, 1] }}
            role="dialog"
            aria-modal="true"
            className="relative z-10 w-full max-w-md rounded-2xl border border-sky-200/80 bg-white p-6 shadow-elevated"
          >
            <button
              type="button"
              onClick={onCancel}
              disabled={loading}
              className="absolute right-4 top-4 rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-[#EAF6FF] hover:text-[#101828] disabled:opacity-50"
              aria-label="Close modal"
            >
              <X className="h-4 w-4" />
            </button>

            <div className="flex items-start gap-3.5">
              <div className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl ring-1 ${iconCls}`}>
                <AlertTriangle className="h-5 w-5" />
              </div>
              <div className="min-w-0 flex-1 pr-4">
                <h3 className="text-base font-semibold text-[#101828]">{title}</h3>
                <p className="mt-1.5 text-sm leading-relaxed text-ink-muted">
                  {description}
                </p>
              </div>
            </div>

            <div className="mt-6 flex items-center justify-end gap-2.5">
              <button
                type="button"
                onClick={onCancel}
                disabled={loading}
                className="rounded-xl border border-sky-200 bg-white px-4 py-2 text-sm font-medium text-[#101828] transition-colors hover:bg-[#EAF6FF] disabled:opacity-50"
              >
                {cancelLabel}
              </button>
              <button
                type="button"
                onClick={onConfirm}
                disabled={loading}
                className={`inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold text-white shadow-sm transition-colors disabled:cursor-not-allowed disabled:opacity-60 ${confirmBtnCls}`}
              >
                {loading && (
                  <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                )}
                {confirmLabel}
              </button>
            </div>
          </motion.div>
        </div>
      )}
    </AnimatePresence>
  );
}
