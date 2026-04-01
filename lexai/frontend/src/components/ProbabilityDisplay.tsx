import React from 'react';
import { motion } from 'framer-motion';
import { RadialBarChart, RadialBar, PolarAngleAxis, ResponsiveContainer } from 'recharts';
import type { AnalysisResult } from '../store';

interface Props {
  result: AnalysisResult;
}

const VERDICT_COLOR = {
  WIN: '#C9A84C',
  LOSS: '#e05252',
  SETTLEMENT: '#52a8e0',
};

const CONFIDENCE_COLOR = {
  HIGH: '#4caf7a',
  MEDIUM: '#C9A84C',
  LOW: '#e05252',
};

export default function ProbabilityDisplay({ result }: Props) {
  const { probabilities, verdict, confidence } = result;

  const bars = [
    { name: 'Win', value: Math.round(probabilities.win * 100), fill: '#C9A84C' },
    { name: 'Settlement', value: Math.round(probabilities.settlement * 100), fill: '#52a8e0' },
    { name: 'Loss', value: Math.round(probabilities.loss * 100), fill: '#e05252' },
  ];

  return (
    <div className="probability-display">
      {/* Verdict badge */}
      <motion.div
        initial={{ scale: 0.85, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        transition={{ type: 'spring', stiffness: 200, damping: 18 }}
        className="verdict-badge"
        style={{ borderColor: VERDICT_COLOR[verdict] }}
      >
        <div className="verdict-label" style={{ color: VERDICT_COLOR[verdict] }}>
          Predicted Outcome
        </div>
        <div className="verdict-text" style={{ color: VERDICT_COLOR[verdict] }}>
          {verdict}
        </div>
        <div
          className="confidence-pill"
          style={{
            color: CONFIDENCE_COLOR[confidence],
            borderColor: CONFIDENCE_COLOR[confidence],
          }}
        >
          {confidence} CONFIDENCE
        </div>
      </motion.div>

      {/* Radial probability bars */}
      <div className="prob-chart-wrap">
        <ResponsiveContainer width="100%" height={220}>
          <RadialBarChart
            cx="50%"
            cy="50%"
            innerRadius={30}
            outerRadius={100}
            data={bars}
            startAngle={90}
            endAngle={-270}
          >
            <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
            <RadialBar
              dataKey="value"
              background={{ fill: 'rgba(255,255,255,0.04)' }}
              cornerRadius={4}
            />
          </RadialBarChart>
        </ResponsiveContainer>
      </div>

      {/* Legend */}
      <div className="prob-legend">
        {bars.map((b) => (
          <div key={b.name} className="prob-row">
            <div className="prob-label">
              <span className="prob-dot" style={{ background: b.fill }} />
              {b.name}
            </div>
            <div className="prob-bar-track">
              <motion.div
                className="prob-bar-fill"
                style={{ background: b.fill }}
                initial={{ width: 0 }}
                animate={{ width: `${b.value}%` }}
                transition={{ duration: 1, ease: 'easeOut', delay: 0.2 }}
              />
            </div>
            <div className="prob-val" style={{ color: b.fill }}>
              {b.value}%
            </div>
          </div>
        ))}
      </div>

      {/* Latency */}
      <div className="latency-chip">
        ⚡ {result.latencyMs}ms end-to-end
      </div>
    </div>
  );
}
