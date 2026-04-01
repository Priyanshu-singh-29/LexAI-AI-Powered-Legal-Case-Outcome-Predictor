import React from 'react';
import { motion } from 'framer-motion';
import {
  RadarChart, Radar, PolarGrid, PolarAngleAxis,
  ResponsiveContainer, Tooltip,
} from 'recharts';
import type { FactorScores } from '../store';

interface Props {
  scores: FactorScores;
}

const FACTOR_META: Record<keyof FactorScores, { label: string; description: string; positive: boolean }> = {
  evidenceQuality: {
    label: 'Evidence Quality',
    description: 'Strength and admissibility of supporting evidence',
    positive: true,
  },
  judgeAlignment: {
    label: 'Judge Alignment',
    description: 'Historical ruling alignment with case type and jurisdiction',
    positive: true,
  },
  precedentDensity: {
    label: 'Precedent Density',
    description: 'Volume of analogous favorable historical judgments',
    positive: true,
  },
  oppositionStrength: {
    label: 'Opposition Strength',
    description: 'Estimated opposing counsel and argument quality',
    positive: false,
  },
  jurisdictionalBias: {
    label: 'Jurisdictional Bias',
    description: 'Structural bias in the jurisdiction toward plaintiff/defendant',
    positive: true,
  },
};

function scoreColor(score: number, positive: boolean): string {
  const effective = positive ? score : 1 - score;
  if (effective >= 0.7) return '#4caf7a';
  if (effective >= 0.45) return '#C9A84C';
  return '#e05252';
}

export default function FactorScoreChart({ scores }: Props) {
  const keys = Object.keys(scores) as (keyof FactorScores)[];

  const radarData = keys.map((k) => ({
    factor: FACTOR_META[k].label,
    score: Math.round(scores[k] * 100),
    fullMark: 100,
  }));

  return (
    <div className="factor-chart">
      <div className="section-tag">// Factor Analysis</div>
      <h3 className="factor-title">Five-Factor Scoring</h3>
      <p className="factor-sub">XGBoost-derived factor weights from 24 structured features.</p>

      {/* Radar chart */}
      <div className="radar-wrap">
        <ResponsiveContainer width="100%" height={240}>
          <RadarChart data={radarData} cx="50%" cy="50%">
            <PolarGrid stroke="rgba(255,255,255,0.06)" />
            <PolarAngleAxis
              dataKey="factor"
              tick={{ fill: '#8A8680', fontSize: 11 }}
            />
            <Radar
              dataKey="score"
              stroke="#C9A84C"
              fill="#C9A84C"
              fillOpacity={0.15}
              strokeWidth={2}
            />
            <Tooltip
              formatter={(v: number) => [`${v}%`, 'Score']}
              contentStyle={{
                background: '#161921',
                border: '1px solid rgba(201,168,76,0.18)',
                borderRadius: 3,
                color: '#F0EBE0',
                fontSize: 12,
              }}
            />
          </RadarChart>
        </ResponsiveContainer>
      </div>

      {/* Factor rows */}
      <div className="factor-rows">
        {keys.map((k, i) => {
          const meta = FACTOR_META[k];
          const score = scores[k];
          const color = scoreColor(score, meta.positive);
          return (
            <motion.div
              key={k}
              className="factor-row"
              initial={{ opacity: 0, x: -12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ delay: i * 0.06 }}
            >
              <div className="factor-info">
                <div className="factor-name">{meta.label}</div>
                <div className="factor-desc">{meta.description}</div>
              </div>
              <div className="factor-bar-wrap">
                <div className="factor-bar-track">
                  <motion.div
                    className="factor-bar-fill"
                    style={{ background: color }}
                    initial={{ width: 0 }}
                    animate={{ width: `${score * 100}%` }}
                    transition={{ duration: 0.9, ease: 'easeOut', delay: i * 0.08 }}
                  />
                </div>
                <span className="factor-val" style={{ color }}>
                  {Math.round(score * 100)}%
                </span>
              </div>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
