import React from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { useLexAIStore } from '../store';
import CaseInputForm from '../components/CaseInputForm';
import ResultsDashboard from '../components/ResultsDashboard';

function HistorySidebar() {
  const { history, sidebarOpen, toggleSidebar, clearHistory } = useLexAIStore();

  return (
    <aside className={`sidebar ${sidebarOpen ? 'open' : 'closed'}`}>
      <div className="sidebar-header">
        <div className="sidebar-title">
          <span className="section-tag" style={{ margin: 0 }}>// History</span>
        </div>
        <div className="sidebar-actions">
          {history.length > 0 && (
            <button className="clear-btn" onClick={clearHistory} title="Clear history">
              Clear
            </button>
          )}
          <button className="collapse-btn" onClick={toggleSidebar}>
            {sidebarOpen ? '←' : '→'}
          </button>
        </div>
      </div>

      <AnimatePresence>
        {sidebarOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="history-list"
          >
            {history.length === 0 ? (
              <div className="empty-history">
                No analyses yet.<br />
                Run your first case above.
              </div>
            ) : (
              history.map((entry) => (
                <div key={entry.id} className="history-item">
                  <div className="history-case-title">{entry.caseTitle}</div>
                  <div className="history-meta">
                    <span className={`history-verdict verdict-${entry.verdict.toLowerCase()}`}>
                      {entry.verdict}
                    </span>
                    <span className="history-date">
                      {new Date(entry.timestamp).toLocaleDateString()}
                    </span>
                  </div>
                  <div className="history-type">{entry.caseType}</div>
                </div>
              ))
            )}
          </motion.div>
        )}
      </AnimatePresence>
    </aside>
  );
}

export default function AnalysisPage() {
  const { activeTab, sidebarOpen } = useLexAIStore();

  return (
    <div className="app-layout">
      {/* Top Nav */}
      <nav className="app-nav">
        <a href="/" className="logo">
          Lex<span>AI</span>
        </a>
        <div className="nav-center">
          <span className="nav-badge">Attorney Portal · Beta</span>
        </div>
        <div className="nav-right">
          <a href="/index.html" className="nav-link">Home</a>
          <a href="/about.html" className="nav-link">Docs</a>
          <button className="nav-avatar">A</button>
        </div>
      </nav>

      <div className="app-body">
        {/* Sidebar */}
        <HistorySidebar />

        {/* Main content */}
        <main className={`main-content ${sidebarOpen ? '' : 'full'}`}>
          <AnimatePresence mode="wait">
            {activeTab === 'input' ? (
              <CaseInputForm key="input" />
            ) : (
              <ResultsDashboard key="results" />
            )}
          </AnimatePresence>
        </main>
      </div>
    </div>
  );
}
