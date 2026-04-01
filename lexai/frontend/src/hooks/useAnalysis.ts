import { useCallback } from 'react';
import toast from 'react-hot-toast';
import { useLexAIStore } from '../store';
import { analyzeCase } from './useApi';
import type { CaseInput } from '../store';

export const useAnalysis = () => {
  const { caseInput, setResult, setIsAnalyzing, setActiveTab, addToHistory } =
    useLexAIStore();

  const runAnalysis = useCallback(async (overrides?: Partial<CaseInput>) => {
    const input = { ...caseInput, ...overrides } as CaseInput;

    if (!input.summary || !input.jurisdiction || !input.caseType) {
      toast.error('Please fill in Case Type, Jurisdiction, and Summary.');
      return;
    }

    setIsAnalyzing(true);
    const toastId = toast.loading('Running analysis pipeline…');

    try {
      const result = await analyzeCase(input);
      setResult(result);
      setActiveTab('results');
      addToHistory({
        id: result.id,
        caseTitle: input.title || 'Untitled Case',
        caseType: input.caseType,
        verdict: result.verdict,
        timestamp: result.timestamp,
        confidence: result.confidence,
      });
      toast.success(`Analysis complete — ${result.latencyMs}ms`, { id: toastId });
    } catch (err: any) {
      const msg = err?.response?.data?.detail || 'Analysis failed. Please try again.';
      toast.error(msg, { id: toastId });
    } finally {
      setIsAnalyzing(false);
    }
  }, [caseInput, setResult, setIsAnalyzing, setActiveTab, addToHistory]);

  return { runAnalysis };
};
