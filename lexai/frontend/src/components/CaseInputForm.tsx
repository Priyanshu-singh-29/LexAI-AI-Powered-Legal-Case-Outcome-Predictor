import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { useLexAIStore } from '../store';
import { useAnalysis } from '../hooks/useAnalysis';
import PDFUpload from './PDFUpload';

const CASE_TYPES = [
  'Criminal — Theft / Robbery',
  'Criminal — Assault / Battery',
  'Criminal — Fraud / White Collar',
  'Criminal — Drug Offence',
  'Civil — Contract Dispute',
  'Civil — Negligence / Tort',
  'Civil — Property Dispute',
  'Family — Divorce / Custody',
  'Employment — Wrongful Termination',
  'Corporate — M&A Dispute',
  'IP — Patent Infringement',
  'Constitutional — Fundamental Rights',
  'Tax — Assessment Dispute',
  'Other',
];

const JURISDICTIONS = [
  'India — Supreme Court',
  'India — High Court',
  'India — District Court',
  'United States — SCOTUS',
  'United States — Circuit Court',
  'United States — District Court',
  'United Kingdom — Supreme Court',
  'United Kingdom — Court of Appeal',
  'EU — CJEU',
  'EU — ECHR',
  'Australia — Federal Court',
  'Canada — Federal Court',
];

const EVIDENCE_LABELS = ['Very Weak', 'Weak', 'Moderate', 'Strong', 'Very Strong'];

export default function CaseInputForm() {
  const { caseInput, setCaseInput, isAnalyzing } = useLexAIStore();
  const { runAnalysis } = useAnalysis();
  const [showPDFUpload, setShowPDFUpload] = useState(false);

  const set = (key: string, value: any) => setCaseInput({ [key]: value });

  return (
    <motion.div
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      className="case-form"
    >
      <div className="form-header">
        <div className="form-header-text">
          <div className="section-tag">// New Analysis</div>
          <h2 className="form-title">Case Details</h2>
        </div>
        <button
          className="pdf-btn"
          onClick={() => setShowPDFUpload(!showPDFUpload)}
        >
          {showPDFUpload ? '✕ Close' : '📄 Upload PDF'}
        </button>
      </div>

      {showPDFUpload && (
        <PDFUpload onClose={() => setShowPDFUpload(false)} />
      )}

      <div className="form-grid">
        {/* Case Title */}
        <div className="form-group full">
          <label>Case Title</label>
          <input
            type="text"
            placeholder="e.g. State v. Sharma — IPC 302 Murder Appeal"
            value={caseInput.title || ''}
            onChange={(e) => set('title', e.target.value)}
          />
        </div>

        {/* Case Type */}
        <div className="form-group">
          <label>Case Type *</label>
          <select
            value={caseInput.caseType || ''}
            onChange={(e) => set('caseType', e.target.value)}
          >
            <option value="">Select case type</option>
            {CASE_TYPES.map((t) => (
              <option key={t}>{t}</option>
            ))}
          </select>
        </div>

        {/* Jurisdiction */}
        <div className="form-group">
          <label>Jurisdiction *</label>
          <select
            value={caseInput.jurisdiction || ''}
            onChange={(e) => set('jurisdiction', e.target.value)}
          >
            <option value="">Select jurisdiction</option>
            {JURISDICTIONS.map((j) => (
              <option key={j}>{j}</option>
            ))}
          </select>
        </div>

        {/* Evidence Quality Slider */}
        <div className="form-group">
          <label>
            Evidence Quality
            <span className="label-value">
              {EVIDENCE_LABELS[(caseInput.evidenceQuality ?? 2)]}
            </span>
          </label>
          <input
            type="range"
            min={0}
            max={4}
            value={caseInput.evidenceQuality ?? 2}
            onChange={(e) => set('evidenceQuality', Number(e.target.value))}
            className="slider"
          />
          <div className="slider-ticks">
            {EVIDENCE_LABELS.map((l) => (
              <span key={l}>{l}</span>
            ))}
          </div>
        </div>

        {/* Opposition Strength */}
        <div className="form-group">
          <label>
            Opposition Strength
            <span className="label-value">
              {EVIDENCE_LABELS[(caseInput.oppositionStrength ?? 2)]}
            </span>
          </label>
          <input
            type="range"
            min={0}
            max={4}
            value={caseInput.oppositionStrength ?? 2}
            onChange={(e) => set('oppositionStrength', Number(e.target.value))}
            className="slider"
          />
          <div className="slider-ticks">
            {EVIDENCE_LABELS.map((l) => (
              <span key={l}>{l}</span>
            ))}
          </div>
        </div>

        {/* Case Age */}
        <div className="form-group">
          <label>Case Age (months)</label>
          <input
            type="number"
            min={0}
            max={240}
            placeholder="e.g. 18"
            value={caseInput.caseAge ?? ''}
            onChange={(e) => set('caseAge', Number(e.target.value))}
          />
        </div>

        {/* Toggles */}
        <div className="form-group toggles-group">
          <label>Case Flags</label>
          <div className="toggles">
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={caseInput.hasExpert ?? false}
                onChange={(e) => set('hasExpert', e.target.checked)}
              />
              <span>Expert Witness Available</span>
            </label>
            <label className="toggle-label">
              <input
                type="checkbox"
                checked={caseInput.priorConvictions ?? false}
                onChange={(e) => set('priorConvictions', e.target.checked)}
              />
              <span>Prior Convictions / Adverse History</span>
            </label>
          </div>
        </div>

        {/* Case Summary */}
        <div className="form-group full">
          <label>Case Summary *</label>
          <textarea
            rows={6}
            placeholder="Describe the key facts, charges, parties, and any relevant background. The more detail you provide, the more accurate the semantic retrieval will be."
            value={caseInput.summary || ''}
            onChange={(e) => set('summary', e.target.value)}
          />
          <div className="char-count">{(caseInput.summary || '').length} / 2000</div>
        </div>
      </div>

      <div className="form-actions">
        <button
          className="btn-analyze"
          onClick={() => runAnalysis()}
          disabled={isAnalyzing}
        >
          {isAnalyzing ? (
            <>
              <span className="spinner" />
              Running Analysis…
            </>
          ) : (
            'Run Analysis →'
          )}
        </button>
        <p className="form-disclaimer">
          ⚠ Outputs are probabilistic estimates, not legal advice.
        </p>
      </div>
    </motion.div>
  );
}
