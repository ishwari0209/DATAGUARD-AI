import React, { createContext, useCallback, useContext, useState } from 'react';
import { AnimatePresence, motion } from 'framer-motion';
import { AlertCircle, CheckCircle2, Info, X } from 'lucide-react';

const ToastContext = createContext(null);

export function ToastProvider({ children }) {
  const [toasts, setToasts] = useState([]);

  const dismissToast = useCallback((id) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const addToast = useCallback(
    ({ title, message, type = 'info', duration = 4500 }) => {
      const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
      setToasts((prev) => [...prev, { id, title, message, type }]);
      if (duration > 0) {
        setTimeout(() => {
          dismissToast(id);
        }, duration);
      }
      return id;
    },
    [dismissToast]
  );

  const value = {
    toast: addToast,
    success: (message, title = 'Success') =>
      addToast({ title, message, type: 'success' }),
    error: (message, title = 'Error') =>
      addToast({ title, message, type: 'error', duration: 6000 }),
    info: (message, title = 'Notice') =>
      addToast({ title, message, type: 'info' }),
    dismissToast,
  };

  return (
    <ToastContext.Provider value={value}>
      {children}
      <div className="pointer-events-none fixed bottom-4 right-4 z-50 flex w-full max-w-sm flex-col gap-2.5 px-4 sm:px-0">
        <AnimatePresence mode="popLayout">
          {toasts.map((item) => {
            const styles = {
              success: {
                border: 'border-emerald-200',
                iconBg: 'bg-emerald-50 text-emerald-600',
                Icon: CheckCircle2,
              },
              error: {
                border: 'border-rose-200',
                iconBg: 'bg-rose-50 text-rose-600',
                Icon: AlertCircle,
              },
              info: {
                border: 'border-sky-200',
                iconBg: 'bg-[#EAF6FF] text-sky-600',
                Icon: Info,
              },
            }[item.type] || {
              border: 'border-sky-200',
              iconBg: 'bg-[#EAF6FF] text-sky-600',
              Icon: Info,
            };

            const IconComponent = styles.Icon;

            return (
              <motion.div
                key={item.id}
                layout
                initial={{ opacity: 0, y: 18, scale: 0.96 }}
                animate={{ opacity: 1, y: 0, scale: 1 }}
                exit={{ opacity: 0, y: 10, scale: 0.96 }}
                transition={{ duration: 0.2 }}
                className={`pointer-events-auto flex items-start gap-3 rounded-xl border ${styles.border} bg-white/95 p-3.5 shadow-elevated backdrop-blur-md`}
              >
                <div className={`mt-0.5 rounded-lg p-1.5 ${styles.iconBg}`}>
                  <IconComponent className="h-4 w-4" />
                </div>
                <div className="min-w-0 flex-1">
                  {item.title && (
                    <p className="text-xs font-semibold text-ink">{item.title}</p>
                  )}
                  <p className="mt-0.5 text-xs leading-relaxed text-ink-muted">
                    {item.message}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={() => dismissToast(item.id)}
                  className="rounded-md p-1 text-slate-400 transition-colors hover:bg-slate-100 hover:text-slate-600"
                  aria-label="Dismiss notification"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>
    </ToastContext.Provider>
  );
}

export function useToast() {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error('useToast must be used inside a ToastProvider');
  }
  return ctx;
}
