import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { useLexAIStore } from '../store';
import ProbabilityDisplay from './ProbabilityDisplay';
import FactorScoreChart from './FactorScoreChart';
import PrecedentCards from './PrecedentCards';
import StrategyPanel from './StrategyPanel';
import FeedbackWidget from './FeedbackWidget';

type Tab = 'overview' | 'precedents' | 'strategy' | 'feedback';

export default function ResultsDashboard() {
  const { result, resetCase } = useLexAIStore();
  const [tab, setTab] = useState<Tab>('overview');

  if (!result) return null;

  const tabs: { id: Tab; label: string }[] = [
    { id: 'overview', label: '⊞ Overview' },
    { id: 'precedents', label: `📚 Precedents (${result.precedents.length})` },
    { id: 'strategy', label: '💡 Strategy' },
    { id: 'feedback', label: '⭐ Feedback' },
  ];

  return (
    <motion.div
      className="results-dashboard"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
    >
      {/* Header */}
      <div className="results-header">
        <div>
          <div className="section-tag">// Analysis Complete</div>
          <h2 className="results-title">
            Case Analysis Report
            <span className="results-id">#{result.id.slice(0, 8)}</span>
          </h2>
          <p className="results-timestamp">
            {new Date(result.timestamp).toLocaleString()}
          </p>
        </div>
        <button className="btn-new-case" onClick={resetCase}>
          + New Case
        </button>
      </div>

      {/* Tab nav */}
      <div className="tab-nav">
        {tabs.map((t) => (
          <button
            key={t.id}
            className={`tab-btn ${tab === t.id ? 'active' : ''}`}
            onClick={() => setTab(t.id)}
          >
            {t.label}
          </button>
        ))}
      </div>

      {/* Tab content */}
      <div className="tab-content">
        {tab === 'overview' && (
          <motion.div
            key="overview"
            className="overview-grid"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <ProbabilityDisplay result={result} />
            <FactorScoreChart scores={result.factorScores} />
          </motion.div>
        )}

        {tab === 'precedents' && (
          <motion.div
            key="precedents"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <PrecedentCards precedents={result.precedents} />
          </motion.div>
        )}

        {tab === 'strategy' && (
          <motion.div
            key="strategy"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <StrategyPanel
              caseId={result.id}
              keyInsight={result.keyInsight}
              strategy={result.strategy}
              riskTags={result.riskTags}
            />
          </motion.div>
        )}

        {tab === 'feedback' && (
          <motion.div
            key="feedback"
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
          >
            <FeedbackWidget caseId={result.id} />
          </motion.div>
        )}
      </div>
    </motion.div>
  );
}
