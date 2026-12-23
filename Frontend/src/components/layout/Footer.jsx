import React from 'react';
import { Link } from 'react-router-dom';
import BrandLogo from '../common/BrandLogo';

export default function Footer() {
  return (
    <footer className="border-t border-sky-200/80 bg-white/90 backdrop-blur-sm">
      <div className="mx-auto max-w-[1400px] px-4 py-14 sm:px-6 lg:px-10">
        <div className="grid grid-cols-1 gap-10 md:grid-cols-12">
          <div className="md:col-span-6">
            <BrandLogo size="md" />
            <p className="mt-4 max-w-md text-sm leading-relaxed text-ink-muted">
              DataGuard AI is an autonomous multi-agent data quality management
              platform built to validate, inspect, and elevate enterprise
              datasets with transparent governance.
            </p>
          </div>

          <div className="md:col-span-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-subtle">
              Platform
            </h4>
            <ul className="mt-3.5 space-y-2.5 text-sm">
              <li>
                <a href="#home" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Home
                </a>
              </li>
              <li>
                <a href="#features" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Features
                </a>
              </li>
              <li>
                <a href="#how-it-works" className="text-ink-muted transition-colors hover:text-[#101828]">
                  How It Works
                </a>
              </li>
              <li>
                <a href="#about" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Why DataGuard AI
                </a>
              </li>
            </ul>
          </div>

          <div className="md:col-span-3">
            <h4 className="text-xs font-semibold uppercase tracking-wider text-ink-subtle">
              Account
            </h4>
            <ul className="mt-3.5 space-y-2.5 text-sm">
              <li>
                <Link to="/login" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Login
                </Link>
              </li>
              <li>
                <Link to="/signup" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Get Started
                </Link>
              </li>
              <li>
                <Link to="/forgot-password" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Reset Password
                </Link>
              </li>
              <li>
                <Link to="/dashboard" className="text-ink-muted transition-colors hover:text-[#101828]">
                  Dashboard
                </Link>
              </li>
            </ul>
          </div>
        </div>

        <div className="mt-12 flex flex-col items-center justify-between gap-4 border-t border-sky-100 pt-6 text-xs text-ink-subtle sm:flex-row">
          <p>&copy; {new Date().getFullYear()} DataGuard AI. All rights reserved.</p>
          <p>Phase 1 &mdash; Authentication, Dataset Ingestion &amp; Validation</p>
        </div>
      </div>
    </footer>
  );
}
