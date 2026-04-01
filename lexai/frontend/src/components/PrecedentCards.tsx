import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import type { Precedent } from '../store';

interface Props {
  precedents: Precedent[];
}

const OUTCOME_COLOR: Record<Precedent['outcome'], string> = {
  win: '#4caf7a',
  loss: '#e05252',
  settlement: '#52a8e0',
};

export default function PrecedentCards({ precedents }: Props) {
  const [expanded, setExpanded] = useState<string | null>(null);
  const [filter, setFilter] = useState<Precedent['outcome'] | 'all'>('all');

  const filtered =
    filter === 'all' ? precedents : precedents.filter((p) => p.outcome === filter);

  return (
    <div className="precedents-panel">
      <div className="precedents-header">
        <div>
          <div className="section-tag">// Semantic Retrieval</div>
          <h3 className="panel-title">
            Top {filtered.length} Analogous Precedents
          </h3>
        </div>
        <div className="filter-pills">
          {(['all', 'win', 'settlement', 'loss'] as const).map((f) => (
            <button
              key={f}
              className={`filter-pill ${filter === f ? 'active' : ''}`}
              style={filter === f && f !== 'all'
                ? { borderColor: OUTCOME_COLOR[f as Precedent['outcome']], color: OUTCOME_COLOR[f as Precedent['outcome']] }
                : {}}
              onClick={() => setFilter(f)}
            >
              {f === 'all' ? 'All' : f.charAt(0).toUpperCase() + f.slice(1)}
            </button>
          ))}
        </div>
      </div>

      <div className="precedent-list">
        {filtered.map((p, i) => (
          <motion.div
            key={p.id}
            className={`precedent-card ${expanded === p.id ? 'expanded' : ''}`}
            initial={{ opacity: 0, y: 8 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: i * 0.04 }}
            onClick={() => setExpanded(expanded === p.id ? null : p.id)}
          >
            <div className="precedent-top">
              <div className="precedent-meta">
                <span
                  className="outcome-badge"
                  style={{ color: OUTCOME_COLOR[p.outcome], borderColor: OUTCOME_COLOR[p.outcome] }}
                >
                  {p.outcome.toUpperCase()}
                </span>
                <span className="precedent-court">{p.court}</span>
                <span className="precedent-year">{p.year}</span>
              </div>
              <div className="similarity-chip">
                {Math.round(p.similarity * 100)}% match
              </div>
            </div>

            <div className="precedent-title">{p.title}</div>
            <div className="precedent-citation">{p.citation}</div>

            <AnimatePresence>
              {expanded === p.id && (
                <motion.div
                  initial={{ height: 0, opacity: 0 }}
                  animate={{ height: 'auto', opacity: 1 }}
                  exit={{ height: 0, opacity: 0 }}
                  className="precedent-snippet"
                >
                  <p>{p.snippet}</p>
                </motion.div>
              )}
            </AnimatePresence>

            <div className="precedent-expand-hint">
              {expanded === p.id ? '▲ Collapse' : '▼ View excerpt'}
            </div>
          </motion.div>
        ))}
      </div>
    </div>
  );
}
