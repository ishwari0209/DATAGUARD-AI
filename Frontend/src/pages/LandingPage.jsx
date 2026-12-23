import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import {
  Activity,
  ArrowRight,
  Bot,
  CheckCheck,
  CheckCircle2,
  Columns3,
  CopyCheck,
  Database,
  FileBarChart2,
  FileCheck2,
  FileSpreadsheet,
  Layers,
  LineChart,
  Lock,
  SearchCheck,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  UploadCloud,
  Wand2,
} from 'lucide-react';
import Navbar from '../components/layout/Navbar';
import Footer from '../components/layout/Footer';
import { PageTransition } from '../components/common/MotionPrimitives';

const FEATURES = [
  {
    title: 'Missing Value Detection',
    description:
      'Pinpoint null, empty, and malformed cells across every column with structured coverage diagnostics and column-level completeness metrics.',
    icon: SearchCheck,
    tag: 'Completeness',
    accent: 'bg-[#EAF6FF] text-sky-600 ring-sky-200',
  },
  {
    title: 'Duplicate Detection',
    description:
      'Identify exact and near-duplicate records before they distort downstream analytics, KPI reporting, or machine learning pipelines.',
    icon: CopyCheck,
    tag: 'Uniqueness',
    accent: 'bg-[#EAF6FF] text-sky-600 ring-sky-200',
  },
  {
    title: 'Anomaly Detection',
    description:
      'Surface statistical outliers, unexpected schema drifts, and type mismatches across high-volume CSV and Excel datasets.',
    icon: ShieldAlert,
    tag: 'Integrity',
    accent: 'bg-amber-50 text-amber-600 ring-amber-200/80',
  },
  {
    title: 'Intelligent Data Correction',
    description:
      'Generate explainable remediation proposals tailored to column semantics without silently altering raw uploaded source files.',
    icon: Wand2,
    tag: 'Remediation',
    accent: 'bg-indigo-50 text-indigo-600 ring-indigo-200/80',
  },
  {
    title: 'Supervisor Verification',
    description:
      'Ensure every automated recommendation passes multi-agent supervisor verification and human-in-the-loop review before approval.',
    icon: ShieldCheck,
    tag: 'Governance',
    accent: 'bg-emerald-50 text-emerald-600 ring-emerald-200/80',
  },
];

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'Upload Dataset',
    detail: 'Ingest CSV or XLSX datasets with instant header, encoding, and size validation.',
    icon: UploadCloud,
  },
  {
    step: '02',
    title: 'Data Analysis',
    detail: 'Profile table dimensions, column schemas, and structural integrity.',
    icon: LineChart,
  },
  {
    step: '03',
    title: 'Specialized AI Agents',
    detail: 'Dedicated agents inspect missing values, duplicates, and anomalies.',
    icon: Bot,
  },
  {
    step: '04',
    title: 'Supervisor Verification',
    detail: 'Cross-check proposals for accuracy and zero unintended data drift.',
    icon: ShieldCheck,
  },
  {
    step: '05',
    title: 'Clean Dataset',
    detail: 'Export verified, audit-ready data with full quality reporting.',
    icon: FileCheck2,
  },
];

const WHY_POINTS = [
  {
    title: 'Automated data inspection',
    detail: 'Eliminate hours of manual spreadsheet checks with deterministic structural validation.',
  },
  {
    title: 'Intelligent data quality analysis',
    detail: 'Combine statistical profiling with multi-agent reasoning to catch subtle defects.',
  },
  {
    title: 'Explainable correction suggestions',
    detail: 'Inspect clear rationale behind every proposed repair prior to approval.',
  },
  {
    title: 'Reliable verification',
    detail: 'Strict user isolation and supervisor-level checks protect dataset integrity.',
  },
  {
    title: 'Data quality reporting',
    detail: 'Track dataset readiness, validation status, and audit metrics in one workspace.',
  },
];

const PREVIEW_ROWS = [
  {
    id: 'CUS-1042',
    name: 'Elena Rostova',
    region: 'EU-West',
    amount: '$14,820.00',
    dtype: 'Decimal',
    status: 'Validated',
  },
  {
    id: 'CUS-1043',
    name: 'Marcus Vance',
    region: 'US-East',
    amount: '$9,450.50',
    dtype: 'Decimal',
    status: 'Validated',
  },
  {
    id: 'CUS-1044',
    name: 'Priya Nair',
    region: 'AP-South',
    amount: '$22,100.00',
    dtype: 'Decimal',
    status: 'Validated',
  },
  {
    id: 'CUS-1045',
    name: 'Liam O’Connor',
    region: 'US-West',
    amount: '$6,780.25',
    dtype: 'Decimal',
    status: 'Validated',
  },
];

const SCHEMA_BARS = [
  { label: 'Text', count: 6, width: '78%', color: 'bg-sky-400' },
  { label: 'Integer', count: 4, width: '54%', color: 'bg-[#101828]' },
  { label: 'Decimal', count: 3, width: '40%', color: 'bg-sky-500' },
  { label: 'Datetime', count: 1, width: '18%', color: 'bg-sky-300' },
];

export default function LandingPage() {
  return (
    <PageTransition className="min-h-screen">
      <Navbar />

      {/* Hero Section */}
      <section id="home" className="relative overflow-hidden border-b border-sky-200/75 bg-white/40">
        {/* Subtle Sky-Blue Grid & Ambient Radial Glow */}
        <div className="bg-sky-grid pointer-events-none absolute inset-0 opacity-60" aria-hidden="true" />
        <div
          className="pointer-events-none absolute left-1/2 top-0 h-[520px] w-[1100px] -translate-x-1/2 rounded-full bg-[radial-gradient(ellipse_at_center,rgba(56,189,248,0.20)_0%,rgba(234,246,255,0.45)_45%,transparent_72%)] blur-2xl"
          aria-hidden="true"
        />

        <div className="relative mx-auto max-w-[1400px] px-4 pb-20 pt-14 sm:px-6 sm:pt-20 lg:px-10 lg:pb-24">
          <div className="mx-auto max-w-4xl text-center">
            <motion.div
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.35 }}
              className="inline-flex items-center gap-2 rounded-full border border-sky-200 bg-white/90 px-4 py-1.5 text-xs font-semibold text-[#101828] shadow-card backdrop-blur-sm"
            >
              <Sparkles className="h-3.5 w-3.5 text-brand-500" />
              Autonomous Multi-Agent Data Quality Management
            </motion.div>

            <motion.h1
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.42, delay: 0.05 }}
              className="mt-6 text-4xl font-bold tracking-[-0.025em] text-[#101828] sm:text-5xl lg:text-[56px] lg:leading-[1.08]"
            >
              Make Your Data Clean.{' '}
              <span className="bg-gradient-to-r from-[#101828] via-[#0369A1] to-[#0EA5E9] bg-clip-text text-transparent">
                Make Your Decisions Smarter.
              </span>
            </motion.h1>

            <motion.p
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.42, delay: 0.1 }}
              className="mx-auto mt-6 max-w-3xl text-base leading-relaxed text-ink-muted sm:text-lg lg:text-[19px]"
            >
              An intelligent data quality management platform that helps
              identify, analyze and improve dataset quality through automated
              validation and collaborative AI agents.
            </motion.p>

            <motion.div
              initial={{ opacity: 0, y: 12 }}
              animate={{ opacity: 1, y: 0 }}
              transition={{ duration: 0.42, delay: 0.15 }}
              className="mt-9 flex flex-col items-center justify-center gap-3.5 sm:flex-row"
            >
              <motion.div whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                <Link
                  to="/signup"
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl bg-[#101828] px-7 py-3.5 text-sm font-semibold text-white shadow-elevated transition-all hover:bg-[#1D2939] hover:shadow-sky-glow sm:w-auto"
                >
                  Get Started
                  <ArrowRight className="h-4 w-4 text-brand-400" />
                </Link>
              </motion.div>
              <motion.div whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                <a
                  href="#features"
                  className="inline-flex w-full items-center justify-center gap-2 rounded-xl border border-sky-200 bg-white/95 px-7 py-3.5 text-sm font-semibold text-[#101828] shadow-card transition-all hover:border-sky-300 hover:bg-[#EAF6FF] sm:w-auto"
                >
                  Explore Features
                </a>
              </motion.div>
            </motion.div>

            {/* Quick Capability Strip */}
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ duration: 0.5, delay: 0.2 }}
              className="mt-8 flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-xs font-medium text-ink-subtle"
            >
              <span className="inline-flex items-center gap-1.5">
                <CheckCircle2 className="h-3.5 w-3.5 text-sky-500" />
                CSV &amp; XLSX Schema Validation
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Columns3 className="h-3.5 w-3.5 text-sky-500" />
                Automated Data Type Detection
              </span>
              <span className="inline-flex items-center gap-1.5">
                <Lock className="h-3.5 w-3.5 text-sky-500" />
                Firebase Zero-Trust Isolation
              </span>
            </motion.div>
          </div>

          {/* Larger, Detailed Product Dashboard Preview */}
          <motion.div
            initial={{ opacity: 0, y: 26 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.22, ease: [0.22, 1, 0.36, 1] }}
            className="relative mx-auto mt-14 w-full max-w-[1320px]"
          >
            {/* Subtle blue aura behind preview window */}
            <div
              className="pointer-events-none absolute -inset-4 rounded-3xl bg-gradient-to-b from-sky-300/20 via-sky-200/10 to-transparent blur-xl"
              aria-hidden="true"
            />

            <div className="relative overflow-hidden rounded-2xl border border-sky-200/90 bg-white shadow-elevated">
              {/* Mock Browser Chrome */}
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-sky-100 bg-[#F5FAFF] px-5 py-3.5">
                <div className="flex items-center gap-2">
                  <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                  <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                  <span className="h-2.5 w-2.5 rounded-full bg-slate-300" />
                </div>
                <div className="rounded-lg border border-sky-200/80 bg-white px-4 py-1 font-mono text-[11px] text-ink-muted shadow-sm">
                  app.dataguard.ai/dashboard/datasets/preview
                </div>
                <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1 text-[11px] font-semibold text-emerald-700">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-500" />
                  Validation Engine Ready
                </span>
              </div>

              {/* Mock Workspace Body */}
              <div className="grid grid-cols-1 gap-5 bg-[#F4FAFF]/80 p-5 lg:grid-cols-12 lg:p-6">
                {/* Left Enterprise Sidebar */}
                <div className="hidden flex-col justify-between rounded-2xl border border-sky-200/75 bg-white p-4 shadow-card lg:col-span-3 lg:flex">
                  <div>
                    <p className="px-2.5 text-[11px] font-semibold uppercase tracking-wider text-ink-subtle">
                      DataGuard Workspace
                    </p>
                    <div className="mt-3 space-y-1 text-xs font-medium">
                      <div className="flex items-center gap-2.5 rounded-xl px-3 py-2.5 text-ink-muted">
                        <Activity className="h-4 w-4 text-sky-500" />
                        Overview
                      </div>
                      <div className="flex items-center gap-2.5 rounded-xl bg-[#101828] px-3 py-2.5 text-white shadow-sm">
                        <Database className="h-4 w-4 text-brand-400" />
                        Datasets
                      </div>
                      <div className="flex items-center justify-between rounded-xl px-3 py-2.5 text-ink-muted">
                        <span className="flex items-center gap-2.5">
                          <Bot className="h-4 w-4 text-slate-400" />
                          AI Agents
                        </span>
                        <span className="rounded-md bg-[#EAF6FF] px-1.5 py-0.5 text-[10px] font-semibold text-sky-700">
                          Phase 2
                        </span>
                      </div>
                      <div className="flex items-center justify-between rounded-xl px-3 py-2.5 text-ink-muted">
                        <span className="flex items-center gap-2.5">
                          <CheckCheck className="h-4 w-4 text-slate-400" />
                          Corrections
                        </span>
                        <span className="rounded-md bg-[#EAF6FF] px-1.5 py-0.5 text-[10px] font-semibold text-sky-700">
                          Phase 2
                        </span>
                      </div>
                      <div className="flex items-center justify-between rounded-xl px-3 py-2.5 text-ink-muted">
                        <span className="flex items-center gap-2.5">
                          <FileBarChart2 className="h-4 w-4 text-slate-400" />
                          Reports
                        </span>
                        <span className="rounded-md bg-[#EAF6FF] px-1.5 py-0.5 text-[10px] font-semibold text-sky-700">
                          Phase 2
                        </span>
                      </div>
                    </div>
                  </div>

                  <div className="mt-6 rounded-xl border border-sky-200/80 bg-[#EAF6FF]/70 p-3.5">
                    <p className="text-[11px] font-semibold text-[#101828]">
                      Zero-Trust Isolation
                    </p>
                    <p className="mt-1 text-[11px] leading-relaxed text-ink-muted">
                      Original files remain immutable while Pandas profiles schemas safely.
                    </p>
                  </div>
                </div>

                {/* Main Preview Canvas */}
                <div className="space-y-5 lg:col-span-9">
                  {/* Top KPI Row */}
                  <div className="grid grid-cols-2 gap-3.5 sm:grid-cols-4">
                    {[
                      { label: 'Source Dataset', val: 'customers_q4.csv', sub: '2.4 MB · CSV' },
                      { label: 'Table Dimensions', val: '12,480 × 14', sub: 'Rows × Columns' },
                      { label: 'Header Check', val: '14 / 14 Unique', sub: '0 duplicates' },
                      { label: 'Validation State', val: 'Passed', sub: 'Ready for preview' },
                    ].map((stat) => (
                      <div
                        key={stat.label}
                        className="rounded-xl border border-sky-200/75 bg-white p-3.5 shadow-card"
                      >
                        <p className="text-[11px] font-medium text-ink-subtle">
                          {stat.label}
                        </p>
                        <p className="mt-1 truncate text-sm font-bold text-[#101828]">
                          {stat.val}
                        </p>
                        <p className="mt-0.5 text-[11px] text-sky-600 font-medium">
                          {stat.sub}
                        </p>
                      </div>
                    ))}
                  </div>

                  {/* Middle Split: Schema Profile + Sample Table */}
                  <div className="grid grid-cols-1 gap-4 xl:grid-cols-12">
                    <div className="rounded-xl border border-sky-200/75 bg-white p-4 shadow-card xl:col-span-4">
                      <div className="flex items-center justify-between">
                        <span className="flex items-center gap-2 text-xs font-semibold text-[#101828]">
                          <Layers className="h-3.5 w-3.5 text-sky-500" />
                          Inferred Type Profile
                        </span>
                        <span className="font-mono text-[11px] text-ink-subtle">14 cols</span>
                      </div>
                      <div className="mt-4 space-y-3">
                        {SCHEMA_BARS.map((bar) => (
                          <div key={bar.label} className="space-y-1">
                            <div className="flex items-center justify-between text-[11px]">
                              <span className="font-medium text-ink-muted">{bar.label}</span>
                              <span className="font-mono font-semibold text-[#101828]">
                                {bar.count} cols
                              </span>
                            </div>
                            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#EAF6FF]">
                              <div
                                className={`h-full rounded-full ${bar.color}`}
                                style={{ width: bar.width }}
                              />
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>

                    <div className="overflow-hidden rounded-xl border border-sky-200/75 bg-white shadow-card xl:col-span-8">
                      <div className="flex items-center justify-between border-b border-sky-100 bg-[#F8FCFF] px-4 py-3">
                        <span className="flex items-center gap-2 text-xs font-semibold text-[#101828]">
                          <FileSpreadsheet className="h-4 w-4 text-sky-500" />
                          Ingested Dataset Sample Preview
                        </span>
                        <span className="rounded-md bg-[#EAF6FF] px-2 py-0.5 font-mono text-[10px] font-semibold text-sky-700">
                          Pandas Schema Check
                        </span>
                      </div>
                      <div className="overflow-x-auto">
                        <table className="min-w-full divide-y divide-sky-100 text-left text-xs">
                          <thead className="bg-[#F8FCFF] text-[11px] text-ink-subtle">
                            <tr>
                              <th className="px-4 py-2.5 font-semibold">Record ID</th>
                              <th className="px-4 py-2.5 font-semibold">Customer</th>
                              <th className="px-4 py-2.5 font-semibold">Region</th>
                              <th className="px-4 py-2.5 font-semibold">Revenue</th>
                              <th className="px-4 py-2.5 font-semibold">Status</th>
                            </tr>
                          </thead>
                          <tbody className="divide-y divide-slate-100 bg-white">
                            {PREVIEW_ROWS.map((r) => (
                              <tr key={r.id} className="hover:bg-[#F5FAFF]">
                                <td className="whitespace-nowrap px-4 py-2.5 font-mono text-ink-subtle">
                                  {r.id}
                                </td>
                                <td className="whitespace-nowrap px-4 py-2.5 font-medium text-[#101828]">
                                  {r.name}
                                </td>
                                <td className="whitespace-nowrap px-4 py-2.5 text-ink-muted">
                                  {r.region}
                                </td>
                                <td className="whitespace-nowrap px-4 py-2.5 font-mono text-[#101828]">
                                  {r.amount}
                                </td>
                                <td className="whitespace-nowrap px-4 py-2.5">
                                  <span className="inline-flex items-center gap-1 rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-medium text-emerald-700">
                                    <CheckCircle2 className="h-3 w-3" />
                                    {r.status}
                                  </span>
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  </div>
                </div>
              </div>
            </div>
          </motion.div>
        </div>
      </section>

      {/* Features Section */}
      <section id="features" className="mx-auto max-w-[1400px] px-4 py-20 sm:px-6 lg:px-10 lg:py-24">
        <div className="mx-auto max-w-3xl text-center">
          <p className="text-xs font-bold uppercase tracking-widest text-sky-600">
            Capabilities
          </p>
          <h2 className="mt-2.5 text-3xl font-bold tracking-tight text-[#101828] sm:text-4xl">
            Built for End-to-End Dataset Integrity
          </h2>
          <p className="mt-3.5 text-base leading-relaxed text-ink-muted">
            From deterministic ingestion checks today to collaborative multi-agent
            remediation across your entire data lifecycle.
          </p>
        </div>

        {/* Balanced 6-column bento grid (3 on top row, 2 wider cards on bottom row) */}
        <div className="mt-14 grid grid-cols-1 gap-6 md:grid-cols-2 lg:grid-cols-6">
          {FEATURES.map((feature, idx) => {
            const Icon = feature.icon;
            const spanClass = idx < 3 ? 'lg:col-span-2' : 'lg:col-span-3';
            return (
              <motion.div
                key={feature.title}
                initial={{ opacity: 0, y: 18 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.35, delay: idx * 0.05 }}
                whileHover={{ y: -4 }}
                className={`group rounded-2xl border border-sky-200/80 bg-white/95 p-7 shadow-card transition-all hover:border-sky-300 hover:shadow-elevated ${spanClass}`}
              >
                <div className="flex items-center justify-between">
                  <div
                    className={`inline-flex h-11 w-11 items-center justify-center rounded-xl ring-1 ring-inset ${feature.accent}`}
                  >
                    <Icon className="h-5 w-5" />
                  </div>
                  <span className="rounded-full border border-sky-100 bg-[#F4FAFF] px-2.5 py-0.5 text-[11px] font-semibold text-sky-700">
                    {feature.tag}
                  </span>
                </div>
                <h3 className="mt-5 text-lg font-semibold text-[#101828]">
                  {feature.title}
                </h3>
                <p className="mt-2.5 text-sm leading-relaxed text-ink-muted">
                  {feature.description}
                </p>
              </motion.div>
            );
          })}
        </div>
      </section>

      {/* How It Works */}
      <section
        id="how-it-works"
        className="border-y border-sky-200/75 bg-white/75 py-20 backdrop-blur-sm lg:py-24"
      >
        <div className="mx-auto max-w-[1400px] px-4 sm:px-6 lg:px-10">
          <div className="mx-auto max-w-3xl text-center">
            <p className="text-xs font-bold uppercase tracking-widest text-sky-600">
              How It Works
            </p>
            <h2 className="mt-2.5 text-3xl font-bold tracking-tight text-[#101828] sm:text-4xl">
              Structured Five-Stage Quality Pipeline
            </h2>
            <p className="mt-3.5 text-base text-ink-muted">
              Upload Dataset &rarr; Data Analysis &rarr; Specialized AI Agents &rarr; Supervisor Verification &rarr; Clean Dataset
            </p>
          </div>

          <div className="mt-14 grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-5">
            {WORKFLOW_STEPS.map((item, idx) => {
              const Icon = item.icon;
              return (
                <motion.div
                  key={item.step}
                  initial={{ opacity: 0, y: 16 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  viewport={{ once: true, amount: 0.2 }}
                  transition={{ duration: 0.32, delay: idx * 0.06 }}
                  whileHover={{ y: -3 }}
                  className="relative flex flex-col rounded-2xl border border-sky-200/80 bg-white p-6 shadow-card transition-all hover:border-sky-300 hover:shadow-elevated"
                >
                  <div className="flex items-center justify-between">
                    <span className="inline-flex rounded-lg bg-[#EAF6FF] px-2.5 py-1 font-mono text-xs font-bold text-sky-700">
                      {item.step}
                    </span>
                    <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-sky-100 bg-[#F5FAFF] text-[#101828]">
                      <Icon className="h-4 w-4 text-sky-600" />
                    </div>
                  </div>
                  <h3 className="mt-5 text-base font-semibold text-[#101828]">
                    {item.title}
                  </h3>
                  <p className="mt-2 text-xs leading-relaxed text-ink-muted">
                    {item.detail}
                  </p>
                </motion.div>
              );
            })}
          </div>
        </div>
      </section>

      {/* Why DataGuard AI */}
      <section id="about" className="mx-auto max-w-[1400px] px-4 py-20 sm:px-6 lg:px-10 lg:py-24">
        <div className="grid grid-cols-1 items-center gap-12 lg:grid-cols-12">
          <div className="rounded-3xl border border-sky-200/80 bg-white/95 p-8 shadow-card lg:col-span-5 lg:p-10">
            <p className="text-xs font-bold uppercase tracking-widest text-sky-600">
              Why DataGuard AI
            </p>
            <h2 className="mt-3 text-3xl font-bold tracking-tight text-[#101828]">
              Reliable Data Governance Without Guesswork
            </h2>
            <p className="mt-4 text-sm leading-relaxed text-ink-muted sm:text-base">
              Modern analytics and AI pipelines fail when upstream data is
              unverified. DataGuard AI combines strict ingestion validation with
              explainable multi-agent oversight so teams trust every row.
            </p>
            <div className="mt-7">
              <Link
                to="/signup"
                className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
              >
                Create your workspace
                <ArrowRight className="h-4 w-4 text-brand-400" />
              </Link>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:col-span-7">
            {WHY_POINTS.map((point, idx) => (
              <motion.div
                key={point.title}
                initial={{ opacity: 0, y: 14 }}
                whileInView={{ opacity: 1, y: 0 }}
                viewport={{ once: true, amount: 0.2 }}
                transition={{ duration: 0.3, delay: idx * 0.05 }}
                whileHover={{ y: -2 }}
                className={`rounded-2xl border border-sky-200/80 bg-white/95 p-6 shadow-card transition-all hover:border-sky-300 hover:shadow-elevated ${
                  idx === WHY_POINTS.length - 1 ? 'sm:col-span-2' : ''
                }`}
              >
                <div className="flex items-start gap-3.5">
                  <div className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-[#EAF6FF] text-sky-600">
                    <CheckCircle2 className="h-4 w-4" />
                  </div>
                  <div>
                    <h3 className="text-base font-semibold text-[#101828]">
                      {point.title}
                    </h3>
                    <p className="mt-1.5 text-xs leading-relaxed text-ink-muted sm:text-sm">
                      {point.detail}
                    </p>
                  </div>
                </div>
              </motion.div>
            ))}
          </div>
        </div>
      </section>

      {/* CTA Section */}
      <section className="mx-auto max-w-[1400px] px-4 pb-20 sm:px-6 lg:px-10">
        <div className="relative overflow-hidden rounded-3xl border border-sky-300/30 bg-[#101828] px-6 py-16 text-center shadow-elevated sm:px-14">
          <div
            className="pointer-events-none absolute left-1/2 top-0 h-72 w-[700px] -translate-x-1/2 rounded-full bg-[radial-gradient(ellipse_at_center,rgba(56,189,248,0.28)_0%,transparent_70%)] blur-2xl"
            aria-hidden="true"
          />
          <div className="relative">
            <h2 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">
              Ready to Improve Your Data Quality?
            </h2>
            <p className="mx-auto mt-4 max-w-2xl text-sm leading-relaxed text-slate-300 sm:text-base">
              Create an account to upload CSV and Excel datasets, validate schema
              structure, and prepare your pipelines for automated quality checks.
            </p>
            <div className="mt-8 flex justify-center">
              <motion.div whileHover={{ y: -2 }} whileTap={{ scale: 0.98 }}>
                <Link
                  to="/signup"
                  className="inline-flex items-center gap-2 rounded-xl bg-brand-400 px-7 py-3.5 text-sm font-bold text-[#101828] shadow-sky-glow transition-all hover:bg-brand-300"
                >
                  Get Started
                  <ArrowRight className="h-4 w-4" />
                </Link>
              </motion.div>
            </div>
          </div>
        </div>
      </section>

      <Footer />
    </PageTransition>
  );
}
