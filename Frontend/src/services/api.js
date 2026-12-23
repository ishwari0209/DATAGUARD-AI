import axios from 'axios';
import { auth } from '../firebase';

const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000/api';

const api = axios.create({
  baseURL: API_BASE_URL,
  timeout: 60000,
});

api.interceptors.request.use(
  async (config) => {
    if (auth?.currentUser) {
      try {
        const token = await auth.currentUser.getIdToken();
        if (token) {
          config.headers = config.headers || {};
          config.headers.Authorization = `Bearer ${token}`;
        }
      } catch {
        // Proceed without token; server will reject with 401 if protected
      }
    }
    return config;
  },
  (error) => Promise.reject(error)
);

export function extractApiError(error, fallback = 'Something went wrong. Please try again.') {
  if (error?.response?.data?.detail) {
    const detail = error.response.data.detail;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail) && detail[0]?.msg) return detail[0].msg;
  }
  if (error?.code === 'ERR_NETWORK') {
    return 'Unable to connect to the DataGuard AI backend server. Ensure the API server is running.';
  }
  return error?.message || fallback;
}

export default api;
