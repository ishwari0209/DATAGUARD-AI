import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import {
  createUserWithEmailAndPassword,
  onAuthStateChanged,
  sendPasswordResetEmail,
  signInWithEmailAndPassword,
  signOut,
  updateProfile,
} from 'firebase/auth';
import { applyAuthPersistence, auth, isFirebaseConfigured } from '../firebase';
import { fetchCurrentUser } from '../services/datasetService';

const AuthContext = createContext(null);

function mapFirebaseError(error) {
  const code = error?.code || '';
  switch (code) {
    case 'auth/invalid-credential':
    case 'auth/wrong-password':
    case 'auth/user-not-found':
      return 'Invalid email or password. Please verify your credentials and try again.';
    case 'auth/email-already-in-use':
      return 'An account with this email address already exists.';
    case 'auth/weak-password':
      return 'Password is too weak. Use at least 8 characters with letters and numbers.';
    case 'auth/invalid-email':
      return 'Please enter a valid email address.';
    case 'auth/too-many-requests':
      return 'Too many failed attempts. Please wait a moment before trying again.';
    case 'auth/network-request-failed':
      return 'Network error while reaching authentication service. Please check your connection.';
    case 'auth/user-disabled':
      return 'This account has been disabled. Contact support for assistance.';
    default:
      return error?.message || 'Authentication failed. Please try again.';
  }
}

export function AuthProvider({ children }) {
  const [currentUser, setCurrentUser] = useState(null);
  const [backendUser, setBackendUser] = useState(null);
  const [loading, setLoading] = useState(true);

  const syncBackendProfile = useCallback(async (firebaseUser, explicitName = '') => {
    if (!firebaseUser) {
      setBackendUser(null);
      return null;
    }
    try {
      const headers = explicitName ? { 'X-User-Name': explicitName } : {};
      const profile = await fetchCurrentUser(headers);
      setBackendUser(profile);
      return profile;
    } catch {
      // Backend may be offline or Firebase Admin credentials not yet set; keep Firebase session usable
      return null;
    }
  }, []);

  useEffect(() => {
    if (!isFirebaseConfigured || !auth) {
      setLoading(false);
      return () => {};
    }

    const unsubscribe = onAuthStateChanged(auth, async (user) => {
      setCurrentUser(user);
      if (user) {
        await syncBackendProfile(user, user.displayName || '');
      } else {
        setBackendUser(null);
      }
      setLoading(false);
    });

    return () => unsubscribe();
  }, [syncBackendProfile]);

  const signup = useCallback(
    async ({ fullName, email, password }) => {
      if (!isFirebaseConfigured || !auth) {
        throw new Error(
          'Firebase is not configured. Add your Firebase web credentials to Frontend/.env.'
        );
      }
      try {
        await applyAuthPersistence(true);
        const credential = await createUserWithEmailAndPassword(auth, email, password);
        if (fullName?.trim()) {
          await updateProfile(credential.user, { displayName: fullName.trim() });
          await credential.user.reload();
        }
        setCurrentUser(auth.currentUser);
        await syncBackendProfile(auth.currentUser, fullName.trim());
        return auth.currentUser;
      } catch (err) {
        throw new Error(mapFirebaseError(err));
      }
    },
    [syncBackendProfile]
  );

  const login = useCallback(
    async ({ email, password, rememberMe = true }) => {
      if (!isFirebaseConfigured || !auth) {
        throw new Error(
          'Firebase is not configured. Add your Firebase web credentials to Frontend/.env.'
        );
      }
      try {
        await applyAuthPersistence(rememberMe);
        const credential = await signInWithEmailAndPassword(auth, email, password);
        setCurrentUser(credential.user);
        await syncBackendProfile(credential.user, credential.user.displayName || '');
        return credential.user;
      } catch (err) {
        throw new Error(mapFirebaseError(err));
      }
    },
    [syncBackendProfile]
  );

  const resetPassword = useCallback(async (email) => {
    if (!isFirebaseConfigured || !auth) {
      throw new Error(
        'Firebase is not configured. Add your Firebase web credentials to Frontend/.env.'
      );
    }
    try {
      await sendPasswordResetEmail(auth, email);
    } catch (err) {
      throw new Error(mapFirebaseError(err));
    }
  }, []);

  const logout = useCallback(async () => {
    if (!auth) return;
    await signOut(auth);
    setCurrentUser(null);
    setBackendUser(null);
  }, []);

  const displayName = useMemo(() => {
    return (
      backendUser?.full_name ||
      currentUser?.displayName ||
      currentUser?.email?.split('@')[0] ||
      'User'
    );
  }, [backendUser, currentUser]);

  const value = useMemo(
    () => ({
      currentUser,
      backendUser,
      displayName,
      loading,
      isFirebaseConfigured,
      signup,
      login,
      resetPassword,
      logout,
      refreshBackendProfile: () => syncBackendProfile(currentUser, currentUser?.displayName || ''),
    }),
    [currentUser, backendUser, displayName, loading, signup, login, resetPassword, logout, syncBackendProfile]
  );

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const ctx = useContext(AuthContext);
  if (!ctx) {
    throw new Error('useAuth must be used inside an AuthProvider');
  }
  return ctx;
}
