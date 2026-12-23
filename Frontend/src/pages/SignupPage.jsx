import React, { useMemo, useState } from 'react';
import { Link, Navigate, useNavigate } from 'react-router-dom';
import { AlertCircle, ArrowRight, Check, Eye, EyeOff, Lock, Mail, User } from 'lucide-react';
import BrandLogo from '../components/common/BrandLogo';
import { MotionButton, PageTransition } from '../components/common/MotionPrimitives';
import { useAuth } from '../context/AuthContext';
import { useToast } from '../context/ToastContext';

function evaluatePasswordStrength(password) {
  const checks = {
    length: password.length >= 8,
    upper: /[A-Z]/.test(password),
    lower: /[a-z]/.test(password),
    number: /\d/.test(password),
    special: /[^A-Za-z0-9]/.test(password),
  };
  const score = Object.values(checks).filter(Boolean).length;

  let label = 'Too short';
  let barColor = 'bg-slate-200';
  let textColor = 'text-ink-subtle';

  if (password.length > 0) {
    if (score <= 2) {
      label = 'Weak';
      barColor = 'bg-rose-500';
      textColor = 'text-rose-600';
    } else if (score === 3) {
      label = 'Fair';
      barColor = 'bg-amber-500';
      textColor = 'text-amber-600';
    } else if (score === 4) {
      label = 'Good';
      barColor = 'bg-brand-400';
      textColor = 'text-sky-600';
    } else {
      label = 'Strong';
      barColor = 'bg-emerald-500';
      textColor = 'text-emerald-600';
    }
  }

  return { checks, score, label, barColor, textColor };
}

export default function SignupPage() {
  const { currentUser, signup, isFirebaseConfigured } = useAuth();
  const toast = useToast();
  const navigate = useNavigate();

  const [fullName, setFullName] = useState('');
  const [email, setEmail] = useState('');
  const [password, setPassword] = useState('');
  const [confirmPassword, setConfirmPassword] = useState('');
  const [showPassword, setShowPassword] = useState(false);
  const [showConfirm, setShowConfirm] = useState(false);
  const [error, setError] = useState('');
  const [submitting, setSubmitting] = useState(false);

  const strength = useMemo(() => evaluatePasswordStrength(password), [password]);

  if (currentUser) {
    return <Navigate to="/dashboard" replace />;
  }

  const validateForm = () => {
    if (!fullName.trim()) return 'Full name is required.';
    if (fullName.trim().length < 2) return 'Full name must be at least 2 characters.';
    if (!email.trim()) return 'Email address is required.';
    if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(email.trim())) {
      return 'Please enter a valid email address.';
    }
    if (!password) return 'Password is required.';
    if (password.length < 8) return 'Password must be at least 8 characters long.';
    if (!confirmPassword) return 'Please confirm your password.';
    if (password !== confirmPassword) return 'Passwords do not match.';
    return '';
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError('');

    const validationError = validateForm();
    if (validationError) {
      setError(validationError);
      return;
    }

    setSubmitting(true);
    try {
      await signup({
        fullName: fullName.trim(),
        email: email.trim(),
        password,
      });
      toast.success('Your DataGuard AI account is ready.', 'Welcome aboard');
      navigate('/dashboard', { replace: true });
    } catch (err) {
      setError(err.message || 'Unable to create account.');
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <PageTransition className="flex min-h-screen flex-col justify-center px-4 py-12 sm:px-6">
      <div className="mx-auto w-full max-w-md">
        <div className="mb-8 text-center">
          <Link to="/" className="inline-block">
            <BrandLogo size="md" />
          </Link>
          <h1 className="mt-5 text-2xl font-bold tracking-tight text-[#101828]">
            Create your account
          </h1>
          <p className="mt-1.5 text-sm text-ink-muted">
            Start validating and managing your datasets in minutes.
          </p>
        </div>

        <div className="rounded-2xl border border-sky-200/85 bg-white/95 p-6 shadow-elevated backdrop-blur-sm sm:p-8">
          {!isFirebaseConfigured && (
            <div className="mb-5 flex items-start gap-2.5 rounded-xl border border-amber-200 bg-amber-50 p-3.5 text-xs text-amber-800">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-amber-600" />
              <span>
                Firebase client keys are not configured yet. Add your Firebase
                config to <code className="font-mono">Frontend/.env</code> to enable signup.
              </span>
            </div>
          )}

          {error && (
            <div className="mb-5 flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-xs text-rose-700">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-600" />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} noValidate className="space-y-4">
            {/* Full Name */}
            <div>
              <label htmlFor="fullName" className="block text-xs font-semibold text-[#101828]">
                Full Name
              </label>
              <div className="relative mt-1.5">
                <User className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
                <input
                  id="fullName"
                  type="text"
                  autoComplete="name"
                  value={fullName}
                  onChange={(e) => setFullName(e.target.value)}
                  placeholder="Alex Rivera"
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F8FCFF] pl-9 pr-3 text-sm text-[#101828] placeholder:text-slate-400 focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
                />
              </div>
            </div>

            {/* Email */}
            <div>
              <label htmlFor="email" className="block text-xs font-semibold text-[#101828]">
                Email Address
              </label>
              <div className="relative mt-1.5">
                <Mail className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
                <input
                  id="email"
                  type="email"
                  autoComplete="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="alex@company.com"
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F8FCFF] pl-9 pr-3 text-sm text-[#101828] placeholder:text-slate-400 focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
                />
              </div>
            </div>

            {/* Password */}
            <div>
              <label htmlFor="password" className="block text-xs font-semibold text-[#101828]">
                Password
              </label>
              <div className="relative mt-1.5">
                <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
                <input
                  id="password"
                  type={showPassword ? 'text' : 'password'}
                  autoComplete="new-password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Minimum 8 characters"
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F8FCFF] pl-9 pr-10 text-sm text-[#101828] placeholder:text-slate-400 focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
                />
                <button
                  type="button"
                  onClick={() => setShowPassword((s) => !s)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-1 text-slate-400 hover:text-[#101828]"
                  aria-label={showPassword ? 'Hide password' : 'Show password'}
                >
                  {showPassword ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>

              {/* Password Strength Indicator */}
              {password.length > 0 && (
                <div className="mt-2.5 space-y-2 rounded-xl border border-sky-100 bg-[#F4FAFF] p-3">
                  <div className="flex items-center justify-between text-[11px]">
                    <span className="font-medium text-ink-muted">Password strength</span>
                    <span className={`font-semibold ${strength.textColor}`}>
                      {strength.label}
                    </span>
                  </div>
                  <div className="grid grid-cols-5 gap-1">
                    {[1, 2, 3, 4, 5].map((lvl) => (
                      <div
                        key={lvl}
                        className={`h-1.5 rounded-full transition-colors ${
                          strength.score >= lvl ? strength.barColor : 'bg-sky-100'
                        }`}
                      />
                    ))}
                  </div>
                  <div className="grid grid-cols-2 gap-1.5 pt-0.5 text-[11px] text-ink-subtle">
                    <span className={`flex items-center gap-1 ${strength.checks.length ? 'text-emerald-700' : ''}`}>
                      <Check className="h-3 w-3" /> 8+ characters
                    </span>
                    <span className={`flex items-center gap-1 ${strength.checks.upper ? 'text-emerald-700' : ''}`}>
                      <Check className="h-3 w-3" /> Uppercase letter
                    </span>
                    <span className={`flex items-center gap-1 ${strength.checks.number ? 'text-emerald-700' : ''}`}>
                      <Check className="h-3 w-3" /> Number
                    </span>
                    <span className={`flex items-center gap-1 ${strength.checks.special ? 'text-emerald-700' : ''}`}>
                      <Check className="h-3 w-3" /> Special character
                    </span>
                  </div>
                </div>
              )}
            </div>

            {/* Confirm Password */}
            <div>
              <label htmlFor="confirmPassword" className="block text-xs font-semibold text-[#101828]">
                Confirm Password
              </label>
              <div className="relative mt-1.5">
                <Lock className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-sky-500" />
                <input
                  id="confirmPassword"
                  type={showConfirm ? 'text' : 'password'}
                  autoComplete="new-password"
                  value={confirmPassword}
                  onChange={(e) => setConfirmPassword(e.target.value)}
                  placeholder="Re-enter password"
                  className="h-10 w-full rounded-xl border border-sky-200 bg-[#F8FCFF] pl-9 pr-10 text-sm text-[#101828] placeholder:text-slate-400 focus:border-brand-400 focus:bg-white focus:outline-none focus:ring-2 focus:ring-brand-400/20"
                />
                <button
                  type="button"
                  onClick={() => setShowConfirm((s) => !s)}
                  className="absolute right-2.5 top-1/2 -translate-y-1/2 rounded-md p-1 text-slate-400 hover:text-[#101828]"
                  aria-label={showConfirm ? 'Hide confirm password' : 'Show confirm password'}
                >
                  {showConfirm ? <EyeOff className="h-4 w-4" /> : <Eye className="h-4 w-4" />}
                </button>
              </div>
            </div>

            <MotionButton
              type="submit"
              disabled={submitting}
              className="mt-2 flex h-11 w-full items-center justify-center gap-2 rounded-xl bg-[#101828] text-sm font-semibold text-white shadow-sm transition-all hover:bg-[#1D2939] hover:shadow-sky-glow disabled:cursor-not-allowed disabled:opacity-60"
            >
              {submitting ? (
                <>
                  <span className="h-4 w-4 animate-spin rounded-full border-2 border-white/30 border-t-white" />
                  Creating account...
                </>
              ) : (
                <>
                  Create Account
                  <ArrowRight className="h-4 w-4 text-brand-400" />
                </>
              )}
            </MotionButton>
          </form>

          <p className="mt-6 text-center text-xs text-ink-muted">
            Already have an account?{' '}
            <Link to="/login" className="font-semibold text-sky-600 hover:text-sky-700">
              Sign in
            </Link>
          </p>
        </div>
      </div>
    </PageTransition>
  );
}
