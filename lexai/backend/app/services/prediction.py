"""
Prediction Service — Layer 4 of the LexAI pipeline.

Combines BERT embeddings with XGBoost structured features to produce
calibrated win/settle/loss probabilities.
"""
from __future__ import annotations
import asyncio
from dataclasses import dataclass
from typing import List, Literal
import numpy as np
from app.models.schemas import CaseInput, FactorScores, Precedent
from app.ml.loader import ModelLoader
from app.core.config import settings


@dataclass
class PredictionOutput:
    verdict: Literal["WIN", "LOSS", "SETTLEMENT"]
    probabilities: dict
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    factorScores: FactorScores


class PredictionService:
    """
    Two-stage ensemble:
    1. Legal-BERT → 768-dim embedding
    2. XGBoost classifier on [bert_embed + 24 structured features]
    3. Platt scaling for calibrated probabilities
    4. Meta-classifier fuses both outputs
    """

    EVIDENCE_MAP = [0.1, 0.3, 0.55, 0.75, 0.9]
    OPPOSITION_MAP = [0.1, 0.3, 0.55, 0.75, 0.9]

    async def predict(
        self, case_input: CaseInput, precedents: List[Precedent]
    ) -> PredictionOutput:
        if settings.USE_MOCK_MODELS:
            return self._mock_prediction(case_input)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._predict_sync, case_input, precedents)

    def _predict_sync(
        self, case_input: CaseInput, precedents: List[Precedent]
    ) -> PredictionOutput:
        models = ModelLoader.get()

        # 1. BERT embedding of case summary
        bert_embed = models.bert_encode(case_input.summary)  # (768,)

        # 2. Structured features (24-dim)
        structured = self._build_structured_features(case_input, precedents)

        # 3. Combine & run XGBoost
        features = np.concatenate([bert_embed, structured]).reshape(1, -1)
        raw_probs = models.xgb_predict_proba(features)[0]  # [win, settle, loss]

        # 4. Platt-scaled calibration (already applied inside xgb wrapper)
        probs = {
            "win": float(raw_probs[0]),
            "settlement": float(raw_probs[1]),
            "loss": float(raw_probs[2]),
        }

        # 5. Verdict = argmax
        verdict_map = {0: "WIN", 1: "SETTLEMENT", 2: "LOSS"}
        verdict = verdict_map[int(np.argmax(raw_probs))]

        # 6. Confidence from entropy
        entropy = -sum(p * np.log(p + 1e-9) for p in raw_probs)
        confidence = "HIGH" if entropy < 0.6 else ("MEDIUM" if entropy < 1.0 else "LOW")

        # 7. Factor scores
        factor_scores = self._compute_factor_scores(case_input, precedents)

        return PredictionOutput(
            verdict=verdict,
            probabilities=probs,
            confidence=confidence,
            factorScores=factor_scores,
        )

    def _build_structured_features(
        self, c: CaseInput, precedents: List[Precedent]
    ) -> np.ndarray:
        """Build 24-dimensional structured feature vector."""
        evidence_norm = self.EVIDENCE_MAP[c.evidenceQuality]
        opposition_norm = self.OPPOSITION_MAP[c.oppositionStrength]

        precedent_win_rate = (
            sum(1 for p in precedents if p.outcome == "win") / max(len(precedents), 1)
        )
        mean_similarity = (
            sum(p.similarity for p in precedents) / max(len(precedents), 1)
        )
        case_age_norm = min((c.caseAge or 12) / 120.0, 1.0)

        features = [
            evidence_norm,
            opposition_norm,
            precedent_win_rate,
            mean_similarity,
            case_age_norm,
            float(c.hasExpert),
            float(c.priorConvictions),
            float(len(precedents) > 20),             # dense retrieval flag
            float(len(c.summary.split()) / 200.0),   # summary length
            # Jurisdiction one-hot (simplified — 15 dims)
            *self._jurisdiction_onehot(c.jurisdiction),
        ]
        return np.array(features[:24], dtype=np.float32)

    def _jurisdiction_onehot(self, jurisdiction: str) -> List[float]:
        JURISDICTIONS = [
            "India — Supreme Court", "India — High Court", "India — District Court",
            "United States — SCOTUS", "United States — Circuit Court",
            "United States — District Court", "United Kingdom — Supreme Court",
            "United Kingdom — Court of Appeal", "EU — CJEU", "EU — ECHR",
            "Australia — Federal Court", "Canada — Federal Court",
            "Other", "_pad1", "_pad2",
        ]
        vec = [0.0] * 15
        for i, j in enumerate(JURISDICTIONS):
            if j.lower() in jurisdiction.lower():
                vec[i] = 1.0
                break
        return vec

    def _compute_factor_scores(
        self, c: CaseInput, precedents: List[Precedent]
    ) -> FactorScores:
        evidence_q = self.EVIDENCE_MAP[c.evidenceQuality]
        opposition_s = self.OPPOSITION_MAP[c.oppositionStrength]
        precedent_density = min(len(precedents) / 50.0, 1.0)
        judge_alignment = (
            sum(p.similarity for p in precedents[:10] if p.outcome == "win")
            / max(10, 1)
        )
        jurisdictional_bias = 0.55  # Placeholder; computed from judge history DB

        return FactorScores(
            evidenceQuality=round(evidence_q, 3),
            judgeAlignment=round(min(judge_alignment, 1.0), 3),
            precedentDensity=round(precedent_density, 3),
            oppositionStrength=round(opposition_s, 3),
            jurisdictionalBias=round(jurisdictional_bias, 3),
        )

    def _mock_prediction(self, case_input: CaseInput) -> PredictionOutput:
        """Return deterministic mock data when USE_MOCK_MODELS=true."""
        probs = {"win": 0.62, "settlement": 0.24, "loss": 0.14}
        return PredictionOutput(
            verdict="WIN",
            probabilities=probs,
            confidence="HIGH",
            factorScores=FactorScores(
                evidenceQuality=0.78,
                judgeAlignment=0.65,
                precedentDensity=0.82,
                oppositionStrength=0.45,
                jurisdictionalBias=0.60,
            ),
        )
