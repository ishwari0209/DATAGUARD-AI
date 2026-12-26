import React, { useMemo, useState } from 'react';
import { Link, NavLink, useLocation, useNavigate } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import {
  Activity,
  Bell,
  Bot,
  CheckCheck,
  ChevronDown,
  ChevronLeft,
  ChevronRight,
  Database,
  FileBarChart2,
  FlaskConical,
  LayoutDashboard,
  LogOut,
  Menu,
  Search,
  Settings,
  ShieldCheck,
  User as UserIcon,
  X,
} from 'lucide-react';
import BrandLogo from '../common/BrandLogo';
import { useAuth } from '../../context/AuthContext';
import { useToast } from '../../context/ToastContext';
import { getInitials } from '../../utils/formatters';

const SIDEBAR_ITEMS = [
  { label: 'Overview', to: '/dashboard', icon: LayoutDashboard, active: true },
  { label: 'Datasets', to: '/datasets', icon: Database, active: true },
  { label: 'Data Analysis', to: '/analysis', icon: Activity, active: true },
  { label: 'AI Agents', to: '/agents', icon: Bot, active: true },
  { label: 'Corrections', to: '/corrections', icon: CheckCheck, active: true },
  { label: 'Reports', to: '/reports', icon: FileBarChart2, active: true },
  { label: 'Evaluation', to: '/evaluation', icon: FlaskConical, active: true },
  { label: 'Settings', to: '/settings', icon: Settings, comingSoon: true },
];

export default function DashboardLayout({ children }) {
  const { currentUser, displayName, logout } = useAuth();
  const toast = useToast();
  const location = useLocation();
  const navigate = useNavigate();

  const [collapsed, setCollapsed] = useState(false);
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [profileOpen, setProfileOpen] = useState(false);
  const [notificationsOpen, setNotificationsOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');

  const breadcrumbs = useMemo(() => {
    const path = location.pathname;
    if (path === '/dashboard') return ['Workspace', 'Overview'];
    if (path === '/datasets') return ['Workspace', 'Datasets'];
    if (path === '/datasets/upload') return ['Workspace', 'Datasets', 'Upload'];
    if (path.startsWith('/datasets/classify/')) return ['Workspace', 'Datasets', 'Type Detection'];
    if (path.startsWith('/datasets/')) return ['Workspace', 'Datasets', 'Preview'];
    if (path === '/analysis') return ['Workspace', 'Data Analysis'];
    if (path === '/agents') return ['Workspace', 'AI Agents'];
    if (path === '/corrections') return ['Workspace', 'Corrections'];
    if (path === '/reports') return ['Workspace', 'Reports'];
    if (path.startsWith('/text-datasets/')) return ['Workspace', 'Datasets', 'Text Preview'];
    if (path.startsWith('/text-analysis/')) return ['Workspace', 'Data Analysis', 'Text Results'];
    if (path.startsWith('/image-datasets/')) return ['Workspace', 'Datasets', 'Image & Multimodal Preview'];
    if (path.startsWith('/image-analysis/')) return ['Workspace', 'Data Analysis', 'Image & Multimodal Results'];
    if (path === '/evaluation') return ['Workspace', 'Evaluation Engine'];
    if (path === '/settings') return ['Workspace', 'Settings'];
    return ['Workspace'];
  }, [location.pathname]);

  const handleLogout = async () => {
    try {
      await logout();
      toast.info('You have been signed out.');
      navigate('/login');
    } catch {
      toast.error('Failed to sign out. Please try again.');
    }
  };

  const handleSearchSubmit = (e) => {
    e.preventDefault();
    const q = searchQuery.trim();
    navigate(q ? `/datasets?search=${encodeURIComponent(q)}` : '/datasets');
  };

  const SidebarNavContent = ({ isMobile = false }) => (
    <div className="flex h-full flex-col justify-between">
      <div>
        <div className="flex h-[72px] items-center justify-between border-b border-sky-200/75 px-4">
          <Link to="/dashboard" className="flex items-center overflow-hidden">
            {collapsed && !isMobile ? (
              <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-gradient-to-br from-[#101828] to-[#0EA5E9] text-white shadow-sm">
                <ShieldCheck className="h-4 w-4" />
              </div>
            ) : (
              <BrandLogo size="sm" />
            )}
          </Link>
          {!isMobile && (
            <button
              type="button"
              onClick={() => setCollapsed((c) => !c)}
              className="hidden rounded-lg p-1.5 text-slate-400 transition-colors hover:bg-[#EAF6FF] hover:text-[#101828] lg:inline-flex"
              aria-label={collapsed ? 'Expand sidebar' : 'Collapse sidebar'}
            >
              {collapsed ? (
                <ChevronRight className="h-4 w-4" />
              ) : (
                <ChevronLeft className="h-4 w-4" />
              )}
            </button>
          )}
          {isMobile && (
            <button
              type="button"
              onClick={() => setMobileMenuOpen(false)}
              className="rounded-lg p-1.5 text-slate-500 hover:bg-[#EAF6FF]"
              aria-label="Close sidebar"
            >
              <X className="h-5 w-5" />
            </button>
          )}
        </div>

        <div className="p-3.5">
          {(!collapsed || isMobile) && (
            <p className="mb-2 px-3 text-[11px] font-semibold uppercase tracking-wider text-ink-subtle">
              Platform
            </p>
          )}
          <nav className="space-y-1">
            {SIDEBAR_ITEMS.map((item) => {
              const Icon = item.icon;
              return (
                <NavLink
                  key={item.to}
                  to={item.to}
                  onClick={() => isMobile && setMobileMenuOpen(false)}
                  className={({ isActive }) =>
                    `group flex items-center justify-between rounded-xl px-3 py-2.5 text-sm font-medium transition-all ${
                      isActive
                        ? 'bg-[#101828] text-white shadow-sm'
                        : 'text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828]'
                    }`
                  }
                >
                  {({ isActive }) => (
                    <>
                      <span className="flex items-center gap-2.5 truncate">
                        <Icon
                          className={`h-4 w-4 shrink-0 ${
                            isActive
                              ? 'text-brand-400'
                              : 'text-slate-400 group-hover:text-sky-600'
                          }`}
                        />
                        {(!collapsed || isMobile) && (
                          <span className="truncate">{item.label}</span>
                        )}
                      </span>
                      {(!collapsed || isMobile) && item.comingSoon && (
                        <span
                          className={`rounded-md px-1.5 py-0.5 text-[10px] font-semibold ${
                            isActive
                              ? 'bg-white/15 text-sky-200'
                              : 'bg-[#EAF6FF] text-sky-700'
                          }`}
                        >
                          Soon
                        </span>
                      )}
                    </>
                  )}
                </NavLink>
              );
            })}
          </nav>
        </div>
      </div>

      {(!collapsed || isMobile) && (
        <div className="p-3.5">
          <div className="rounded-2xl border border-sky-200/80 bg-gradient-to-br from-[#F4FAFF] to-[#EAF6FF] p-4 shadow-card">
            <div className="flex items-center gap-2">
              <span className="h-2 w-2 rounded-full bg-emerald-500" />
              <p className="text-xs font-semibold text-[#101828]">Phase 2 AI Active</p>
            </div>
            <p className="mt-1.5 text-[11px] leading-relaxed text-ink-muted">
              LangGraph Supervisor, Isolation Forest, and AI Correction Review enabled.
            </p>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <div className="flex min-h-screen">
      {/* Desktop Sidebar */}
      <motion.aside
        animate={{ width: collapsed ? 76 : 264 }}
        transition={{ duration: 0.22, ease: [0.22, 1, 0.36, 1] }}
        className="sticky top-0 hidden h-screen shrink-0 border-r border-sky-200/80 bg-white/95 shadow-[2px_0_18px_rgba(56,189,248,0.05)] backdrop-blur-md lg:block"
      >
        <SidebarNavContent />
      </motion.aside>

      {/* Mobile Sidebar Drawer */}
      <AnimatePresence>
        {mobileMenuOpen && (
          <div className="fixed inset-0 z-50 lg:hidden">
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onClick={() => setMobileMenuOpen(false)}
              className="fixed inset-0 bg-[#101828]/40 backdrop-blur-[2px]"
            />
            <motion.aside
              initial={{ x: -270 }}
              animate={{ x: 0 }}
              exit={{ x: -270 }}
              transition={{ duration: 0.24, ease: [0.22, 1, 0.36, 1] }}
              className="relative z-10 h-full w-72 border-r border-sky-200 bg-white shadow-elevated"
            >
              <SidebarNavContent isMobile />
            </motion.aside>
          </div>
        )}
      </AnimatePresence>

      {/* Main Content Column */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Navbar */}
        <header className="sticky top-0 z-30 flex h-[72px] items-center justify-between gap-4 border-b border-sky-200/75 bg-white/80 px-4 shadow-[0_2px_14px_rgba(56,189,248,0.05)] backdrop-blur-xl sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              className="rounded-xl border border-sky-200/80 bg-white p-2 text-ink-muted hover:bg-[#EAF6FF] hover:text-[#101828] lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-5 w-5" />
            </button>

            {/* Breadcrumb */}
            <nav aria-label="Breadcrumb" className="hidden items-center gap-2 text-sm sm:flex">
              {breadcrumbs.map((crumb, idx) => (
                <React.Fragment key={crumb}>
                  {idx > 0 && <span className="text-sky-300">/</span>}
                  <span
                    className={
                      idx === breadcrumbs.length - 1
                        ? 'font-semibold text-[#101828]'
                        : 'font-medium text-ink-subtle'
                    }
                  >
                    {crumb}
                  </span>
                </React.Fragment>
              ))}
            </nav>
          </div>

          {/* Search + Notifications + Profile */}
          <div className="flex items-center gap-2.5 sm:gap-3.5">
            <form onSubmit={handleSearchSubmit} className="relative hidden md:block">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-sky-500" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search datasets..."
                className="h-10 w-60 rounded-xl border border-sky-200/90 bg-[#F5FAFF] pl-9 pr-3.5 text-xs text-[#101828] placeholder:text-ink-subtle transition-all focus:w-72 focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
              />
            </form>

            {/* Notification Bell */}
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setNotificationsOpen((o) => !o);
                  setProfileOpen(false);
                }}
                className="relative flex h-10 w-10 items-center justify-center rounded-xl border border-sky-200/80 bg-white text-ink-muted shadow-sm transition-colors hover:bg-[#EAF6FF] hover:text-[#101828]"
                aria-label="Notifications"
              >
                <Bell className="h-4 w-4" />
                <span className="absolute right-2.5 top-2.5 h-2 w-2 rounded-full bg-brand-400 ring-2 ring-white" />
              </button>

              <AnimatePresence>
                {notificationsOpen && (
                  <motion.div
                    initial={{ opacity: 0, y: 6, scale: 0.97 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    exit={{ opacity: 0, y: 4, scale: 0.97 }}
                    transition={{ duration: 0.15 }}
                    className="absolute right-0 mt-2 w-72 rounded-2xl border border-sky-200/90 bg-white p-4 shadow-elevated"
                  >
                    <p className="text-xs font-semibold text-[#101828]">Notifications</p>
                    <div className="mt-2.5 rounded-xl border border-sky-100 bg-[#F4FAFF] p-3 text-xs text-ink-muted">
                      <p className="font-semibold text-[#101828]">Workspace ready</p>
                      <p className="mt-1 text-[11px] leading-relaxed text-ink-subtle">
                        Upload CSV or XLSX datasets to inspect headers, types, and sample rows.
                      </p>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>

            {/* Profile Dropdown */}
            <div className="relative">
              <button
                type="button"
                onClick={() => {
                  setProfileOpen((o) => !o);
                  setNotificationsOpen(false);
                }}
                className="flex items-center gap-2.5 rounded-xl border border-sky-200/80 bg-white py-1.5 pl-1.5 pr-3 text-left shadow-sm transition-colors hover:bg-[#EAF6FF]"
              >
                <div className="flex h-7 w-7 items-center justify-center rounded-lg bg-[#101828] text-xs font-semibold text-white">
                  {getInitials(displayName)}
                </div>
                <span className="hidden max-w-[130px] truncate text-xs font-semibold text-[#101828] sm:block">
                  {displayName}
                </span>
                <ChevronDown className="h-3.5 w-3.5 text-ink-subtle" />
              </button>

              <AnimatePresence>
                {profileOpen && (
                  <motion.div
                    initial={{ opacity: 0, y: 6, scale: 0.97 }}
                    animate={{ opacity: 1, y: 0, scale: 1 }}
                    exit={{ opacity: 0, y: 4, scale: 0.97 }}
                    transition={{ duration: 0.15 }}
                    className="absolute right-0 mt-2 w-64 rounded-2xl border border-sky-200/90 bg-white p-2 shadow-elevated"
                  >
                    <div className="border-b border-sky-100 px-3 py-2.5">
                      <p className="truncate text-xs font-semibold text-[#101828]">
                        {displayName}
                      </p>
                      <p className="truncate text-[11px] text-ink-subtle">
                        {currentUser?.email}
                      </p>
                    </div>
                    <div className="mt-1 space-y-0.5">
                      <Link
                        to="/settings"
                        onClick={() => setProfileOpen(false)}
                        className="flex items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-ink-muted transition-colors hover:bg-[#EAF6FF] hover:text-[#101828]"
                      >
                        <UserIcon className="h-3.5 w-3.5" />
                        Account Settings
                      </Link>
                      <button
                        type="button"
                        onClick={handleLogout}
                        className="flex w-full items-center gap-2 rounded-xl px-3 py-2 text-xs font-medium text-rose-600 transition-colors hover:bg-rose-50"
                      >
                        <LogOut className="h-3.5 w-3.5" />
                        Logout
                      </button>
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          </div>
        </header>

        {/* Full-width Enterprise Workspace Body */}
        <main className="mx-auto w-full max-w-[1440px] flex-1 px-4 py-7 sm:px-6 lg:px-8">
          {children}
        </main>
      </div>
    </div>
  );
}
