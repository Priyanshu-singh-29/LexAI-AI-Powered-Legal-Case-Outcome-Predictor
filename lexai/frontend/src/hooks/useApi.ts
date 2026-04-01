import axios from 'axios';
import type { CaseInput, AnalysisResult, Precedent } from '../store';

const api = axios.create({
  baseURL: import.meta.env.VITE_API_URL || 'http://localhost:8000',
  timeout: 30000,
});

// Attach auth token from localStorage (set by Auth0)
api.interceptors.request.use((config) => {
  const token = localStorage.getItem('lexai_token');
  if (token) config.headers.Authorization = `Bearer ${token}`;
  return config;
});

export const analyzeCase = async (input: CaseInput): Promise<AnalysisResult> => {
  const { data } = await api.post('/api/v1/analyze', input);
  return data;
};

export const uploadPDF = async (file: File): Promise<Partial<CaseInput>> => {
  const form = new FormData();
  form.append('file', file);
  const { data } = await api.post('/api/v1/upload-pdf', form, {
    headers: { 'Content-Type': 'multipart/form-data' },
  });
  return data;
};

export const searchPrecedents = async (query: string): Promise<Precedent[]> => {
  const { data } = await api.get('/api/v1/precedents', { params: { q: query } });
  return data;
};

export const regenerateStrategy = async (caseId: string): Promise<string> => {
  const { data } = await api.post(`/api/v1/strategy/generate`, { case_id: caseId });
  return data.strategy;
};

export const submitFeedback = async (
  caseId: string,
  rating: number,
  comments: string
): Promise<void> => {
  await api.post('/api/v1/feedback', { case_id: caseId, rating, comments });
};

export const getHistory = async (page = 1, limit = 20) => {
  const { data } = await api.get('/api/v1/history', { params: { page, limit } });
  return data;
};

export const deleteCase = async (caseId: string): Promise<void> => {
  await api.delete(`/api/v1/case/${caseId}`);
};

export const healthCheck = async (): Promise<boolean> => {
  try {
    await api.get('/api/v1/health');
    return true;
  } catch {
    return false;
  }
};

export default api;
