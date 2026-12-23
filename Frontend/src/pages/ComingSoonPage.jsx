import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight, Clock, Sparkles } from 'lucide-react';
import DashboardLayout from '../components/layout/DashboardLayout';
import { PageTransition } from '../components/common/MotionPrimitives';

export default function ComingSoonPage({ title, description }) {
  return (
    <DashboardLayout>
      <PageTransition>
        <div className="flex min-h-[65vh] flex-col items-center justify-center rounded-2xl border border-sky-200/80 bg-white/95 px-6 py-16 text-center shadow-card">
          <div className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-[#EAF6FF] px-3.5 py-1 text-xs font-semibold text-sky-700">
            <Sparkles className="h-3.5 w-3.5 text-brand-500" />
            Coming in Phase 2
          </div>
          <h1 className="mt-4 text-2xl font-bold tracking-tight text-[#101828]">
            {title}
          </h1>
          <p className="mt-2 max-w-md text-sm leading-relaxed text-ink-muted">
            {description}
          </p>
          <div className="mt-7 flex flex-wrap items-center justify-center gap-3">
            <Link
              to="/datasets/upload"
              className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-xs font-semibold text-white shadow-sm hover:bg-[#1D2939]"
            >
              Upload Dataset
              <ArrowRight className="h-3.5 w-3.5 text-brand-400" />
            </Link>
            <Link
              to="/dashboard"
              className="inline-flex items-center gap-2 rounded-xl border border-sky-200 bg-white px-5 py-2.5 text-xs font-semibold text-[#101828] hover:bg-[#EAF6FF]"
            >
              <Clock className="h-3.5 w-3.5 text-sky-600" />
              Back to Overview
            </Link>
          </div>
        </div>
      </PageTransition>
    </DashboardLayout>
  );
}
