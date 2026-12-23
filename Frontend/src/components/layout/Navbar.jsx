import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { Menu, X, ArrowRight } from 'lucide-react';
import BrandLogo from '../common/BrandLogo';
import { useAuth } from '../../context/AuthContext';

const NAV_LINKS = [
  { label: 'Home', href: '#home' },
  { label: 'Features', href: '#features' },
  { label: 'How It Works', href: '#how-it-works' },
  { label: 'About', href: '#about' },
];

export default function Navbar() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const { currentUser } = useAuth();

  return (
    <header className="sticky top-0 z-40 border-b border-sky-200/75 bg-white/80 shadow-[0_2px_16px_rgba(56,189,248,0.06)] backdrop-blur-xl">
      <div className="mx-auto flex h-[72px] max-w-[1400px] items-center justify-between px-4 sm:px-6 lg:px-10">
        <Link to="/" className="flex items-center focus:outline-none">
          <BrandLogo size="md" />
        </Link>

        {/* Desktop Nav */}
        <nav className="hidden items-center gap-9 md:flex">
          {NAV_LINKS.map((item) => (
            <a
              key={item.href}
              href={item.href}
              className="group relative py-1 text-sm font-medium text-ink-muted transition-colors duration-200 hover:text-[#101828]"
            >
              {item.label}
              <span className="absolute inset-x-0 -bottom-0.5 h-0.5 origin-left scale-x-0 rounded-full bg-brand-400 transition-transform duration-200 group-hover:scale-x-100" />
            </a>
          ))}
        </nav>

        {/* Desktop Actions */}
        <div className="hidden items-center gap-3.5 md:flex">
          {currentUser ? (
            <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.98 }}>
              <Link
                to="/dashboard"
                className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
              >
                Dashboard
                <ArrowRight className="h-4 w-4 text-brand-300" />
              </Link>
            </motion.div>
          ) : (
            <>
              <Link
                to="/login"
                className="rounded-xl px-4 py-2 text-sm font-semibold text-ink-muted transition-all duration-200 hover:bg-[#EAF6FF] hover:text-[#101828]"
              >
                Login
              </Link>
              <motion.div whileHover={{ y: -1 }} whileTap={{ scale: 0.98 }}>
                <Link
                  to="/signup"
                  className="inline-flex items-center gap-2 rounded-xl bg-[#101828] px-5 py-2.5 text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow"
                >
                  Get Started
                  <ArrowRight className="h-4 w-4 text-brand-300" />
                </Link>
              </motion.div>
            </>
          )}
        </div>

        {/* Mobile Hamburger */}
        <button
          type="button"
          onClick={() => setMobileOpen((prev) => !prev)}
          className="inline-flex items-center justify-center rounded-xl border border-sky-200/80 bg-white/90 p-2 text-ink-muted transition-colors hover:bg-[#EAF6FF] hover:text-[#101828] md:hidden"
          aria-label="Toggle navigation menu"
        >
          {mobileOpen ? <X className="h-5 w-5" /> : <Menu className="h-5 w-5" />}
        </button>
      </div>

      {/* Mobile Dropdown */}
      <AnimatePresence>
        {mobileOpen && (
          <motion.div
            initial={{ opacity: 0, height: 0 }}
            animate={{ opacity: 1, height: 'auto' }}
            exit={{ opacity: 0, height: 0 }}
            transition={{ duration: 0.2 }}
            className="overflow-hidden border-t border-sky-200/75 bg-white/95 backdrop-blur-lg md:hidden"
          >
            <div className="space-y-1.5 px-4 py-4">
              {NAV_LINKS.map((item) => (
                <a
                  key={item.href}
                  href={item.href}
                  onClick={() => setMobileOpen(false)}
                  className="block rounded-xl px-3.5 py-2.5 text-sm font-medium text-ink-muted transition-colors hover:bg-[#EAF6FF] hover:text-[#101828]"
                >
                  {item.label}
                </a>
              ))}
              <div className="mt-3 flex flex-col gap-2.5 border-t border-sky-100 pt-3.5">
                {currentUser ? (
                  <Link
                    to="/dashboard"
                    onClick={() => setMobileOpen(false)}
                    className="flex items-center justify-center gap-1.5 rounded-xl bg-[#101828] px-4 py-2.5 text-sm font-semibold text-white"
                  >
                    Go to Dashboard
                    <ArrowRight className="h-4 w-4 text-brand-300" />
                  </Link>
                ) : (
                  <>
                    <Link
                      to="/login"
                      onClick={() => setMobileOpen(false)}
                      className="rounded-xl border border-sky-200 bg-white px-4 py-2.5 text-center text-sm font-semibold text-[#101828] hover:bg-[#EAF6FF]"
                    >
                      Login
                    </Link>
                    <Link
                      to="/signup"
                      onClick={() => setMobileOpen(false)}
                      className="rounded-xl bg-[#101828] px-4 py-2.5 text-center text-sm font-semibold text-white"
                    >
                      Get Started
                    </Link>
                  </>
                )}
              </div>
            </div>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
