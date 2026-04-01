import { create } from 'zustand';
import { devtools, persist } from 'zustand/middleware';

export interface CaseInput {
  title: string;
  caseType: string;
  jurisdiction: string;
  summary: string;
  evidenceQuality: number;
  oppositionStrength: number;
  caseAge: number;
  hasExpert: boolean;
  priorConvictions: boolean;
}

export interface FactorScores {
  evidenceQuality: number;
  judgeAlignment: number;
  precedentDensity: number;
  oppositionStrength: number;
  jurisdictionalBias: number;
}

export interface Precedent {
  id: string;
  title: string;
  court: string;
  year: number;
  outcome: 'win' | 'loss' | 'settlement';
  similarity: number;
  snippet: string;
  citation: string;
}

export interface AnalysisResult {
  id: string;
  verdict: 'WIN' | 'LOSS' | 'SETTLEMENT';
  probabilities: { win: number; loss: number; settlement: number };
  confidence: 'HIGH' | 'MEDIUM' | 'LOW';
  factorScores: FactorScores;
  keyInsight: string;
  strategy: string;
  riskTags: string[];
  precedents: Precedent[];
  latencyMs: number;
  timestamp: string;
}

export interface HistoryEntry {
  id: string;
  caseTitle: string;
  caseType: string;
  verdict: string;
  timestamp: string;
  confidence: string;
}

interface LexAIStore {
  // State
  caseInput: Partial<CaseInput>;
  result: AnalysisResult | null;
  history: HistoryEntry[];
  isAnalyzing: boolean;
  activeTab: 'input' | 'results';
  sidebarOpen: boolean;

  // Actions
  setCaseInput: (input: Partial<CaseInput>) => void;
  setResult: (result: AnalysisResult | null) => void;
  setIsAnalyzing: (v: boolean) => void;
  setActiveTab: (tab: 'input' | 'results') => void;
  addToHistory: (entry: HistoryEntry) => void;
  clearHistory: () => void;
  resetCase: () => void;
  toggleSidebar: () => void;
}

export const useLexAIStore = create<LexAIStore>()(
  devtools(
    persist(
      (set) => ({
        caseInput: {},
        result: null,
        history: [],
        isAnalyzing: false,
        activeTab: 'input',
        sidebarOpen: true,

        setCaseInput: (input) =>
          set((s) => ({ caseInput: { ...s.caseInput, ...input } })),

        setResult: (result) => set({ result }),

        setIsAnalyzing: (v) => set({ isAnalyzing: v }),

        setActiveTab: (tab) => set({ activeTab: tab }),

        addToHistory: (entry) =>
          set((s) => ({ history: [entry, ...s.history].slice(0, 50) })),

        clearHistory: () => set({ history: [] }),

        resetCase: () =>
          set({ caseInput: {}, result: null, activeTab: 'input' }),

        toggleSidebar: () =>
          set((s) => ({ sidebarOpen: !s.sidebarOpen })),
      }),
      { name: 'lexai-store', partialize: (s) => ({ history: s.history }) }
    )
  )
);
