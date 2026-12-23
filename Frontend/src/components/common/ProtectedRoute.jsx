import React from 'react';
import { Navigate, useLocation } from 'react-router-dom';
import { useAuth } from '../../context/AuthContext';
import BrandLogo from './BrandLogo';
import { SkeletonBlock } from './MotionPrimitives';

export default function ProtectedRoute({ children }) {
  const { currentUser, loading } = useAuth();
  const location = useLocation();

  if (loading) {
    return (
      <div className="flex min-h-screen flex-col items-center justify-center bg-canvas px-4">
        <div className="w-full max-w-sm rounded-2xl border border-sky-200/80 bg-white p-6 shadow-elevated">
          <div className="flex items-center justify-between">
            <BrandLogo size="sm" />
            <span className="h-4 w-4 animate-spin rounded-full border-2 border-brand-400/30 border-t-brand-500" />
          </div>
          <div className="mt-6 space-y-3">
            <SkeletonBlock className="h-4 w-2/3" />
            <SkeletonBlock className="h-3 w-full" />
            <SkeletonBlock className="h-3 w-5/6" />
          </div>
          <p className="mt-4 text-xs text-ink-subtle">
            Verifying your authenticated session...
          </p>
        </div>
      </div>
    );
  }

  if (!currentUser) {
    return <Navigate to="/login" state={{ from: location }} replace />;
  }

  return children;
}
