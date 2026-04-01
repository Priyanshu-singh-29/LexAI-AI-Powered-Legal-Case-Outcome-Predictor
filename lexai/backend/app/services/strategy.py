"""
Strategy Service — Layer 5 of the LexAI pipeline.

Uses Anthropic's Claude to generate a RAG-grounded strategic
recommendation. Retrieved precedents are injected into the prompt
to reduce hallucination. Temperature 0.4 for consistency.
"""
from __future__ import annotations
import re
from typing import List, Tuple
import anthropic
from app.models.schemas import CaseInput, Precedent
from app.services.prediction import PredictionOutput
from app.core.config import settings

client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

SYSTEM_PROMPT = """You are LexAI's legal strategy engine — a senior litigation strategist with expertise across Indian, US federal, UK, and EU courts.

Your role: Given a case summary, predicted outcome probabilities, factor scores, and retrieved analogous precedents, generate a precise, jurisdiction-aware strategic recommendation.

Rules:
- Ground every recommendation in the provided precedents. Cite specific cases where relevant.
- Be direct and actionable. No generic advice.
- Identify 1-3 concrete risks the attorney must address.
- Write exactly 4 paragraphs: (1) situation assessment, (2) primary strategy, (3) key risks and mitigation, (4) recommended next steps.
- Always conclude with a disclaimer paragraph separating AI analysis from legal advice.
- Tone: professional, precise, like a senior partner's strategy memo.
"""

def _format_precedents(precedents: List[Precedent]) -> str:
    lines = []
    for i, p in enumerate(precedents, 1):
        lines.append(
            f"{i}. [{p.outcome.upper()}] {p.title} ({p.court}, {p.year}) — "
            f"Similarity: {p.similarity:.0%}\n   {p.snippet[:200]}…"
        )
    return "\n".join(lines)


def _extract_risk_tags(strategy: str) -> List[str]:
    """Extract risk tags from strategy text via simple pattern matching."""
    candidates = [
        "Evidence Gap", "Jurisdictional Risk", "Procedural Weakness",
        "Precedent Deficit", "Expert Gap", "Witness Credibility",
        "Statute of Limitations", "Burden of Proof", "Chain of Custody",
    ]
    found = []
    low = strategy.lower()
    for tag in candidates:
        if tag.lower().replace(" ", "") in low.replace(" ", ""):
            found.append(tag)
        if len(found) >= 4:
            break
    return found or ["Procedural Weakness"]


class StrategyService:

    async def generate(
        self,
        case_input: CaseInput,
        prediction: PredictionOutput,
        top_precedents: List[Precedent],
    ) -> Tuple[str, str, List[str]]:
        """
        Returns (strategy_text, key_insight, risk_tags)
        """
        if settings.USE_MOCK_MODELS or not settings.ANTHROPIC_API_KEY:
            return self._mock_strategy(prediction)

        user_prompt = f"""
CASE DETAILS
─────────────
Type: {case_input.caseType}
Jurisdiction: {case_input.jurisdiction}
Summary: {case_input.summary}

PREDICTION OUTPUT
─────────────────
Verdict: {prediction.verdict} (confidence: {prediction.confidence})
Win probability: {prediction.probabilities['win']:.0%}
Settlement probability: {prediction.probabilities['settlement']:.0%}
Loss probability: {prediction.probabilities['loss']:.0%}

FACTOR SCORES
─────────────
Evidence Quality: {prediction.factorScores.evidenceQuality:.0%}
Judge Alignment: {prediction.factorScores.judgeAlignment:.0%}
Precedent Density: {prediction.factorScores.precedentDensity:.0%}
Opposition Strength: {prediction.factorScores.oppositionStrength:.0%}
Jurisdictional Bias: {prediction.factorScores.jurisdictionalBias:.0%}

TOP RETRIEVED PRECEDENTS
────────────────────────
{_format_precedents(top_precedents)}

Generate the 4-paragraph strategic recommendation now. Start the response with a single-sentence KEY INSIGHT (prefixed "INSIGHT: ").
"""

        message = client.messages.create(
            model=settings.CLAUDE_MODEL,
            max_tokens=settings.CLAUDE_MAX_TOKENS,
            temperature=settings.CLAUDE_TEMPERATURE,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
        )

        full_text = message.content[0].text.strip()

        # Extract KEY INSIGHT line
        key_insight = ""
        strategy_body = full_text
        if full_text.startswith("INSIGHT:"):
            parts = full_text.split("\n", 1)
            key_insight = parts[0].replace("INSIGHT:", "").strip()
            strategy_body = parts[1].strip() if len(parts) > 1 else full_text

        risk_tags = _extract_risk_tags(strategy_body)

        return strategy_body, key_insight, risk_tags

    def _mock_strategy(
        self, prediction: PredictionOutput
    ) -> Tuple[str, str, List[str]]:
        insight = (
            f"With {prediction.probabilities['win']:.0%} win probability and strong precedent density, "
            "the case presents a favorable but contestable position requiring proactive evidence management."
        )
        strategy = (
            "Based on the retrieved precedents and prediction model output, the case exhibits a favorable "
            "evidentiary posture with strong analogy to prior successful outcomes in this jurisdiction. "
            "The high precedent density score indicates that the FAISS retrieval identified numerous "
            "structurally similar cases that resolved in favor of the petitioner.\n\n"

            "Primary recommended strategy: Lead with the strongest physical evidence chain and anchor "
            "all arguments to the top three retrieved precedents, which share the most analogous "
            "factual matrices. Prepare exhibits in sequence of evidential weight, and pre-empt "
            "procedural objections from opposing counsel by filing a motion in limine early.\n\n"

            "Key risks identified: The opposition strength score of 45% suggests moderately capable "
            "opposing counsel who may attempt to challenge chain of custody on secondary exhibits. "
            "Jurisdictional bias is slightly favorable but not determinative — do not rely on it. "
            "Prepare rebuttal materials for the three most likely opposition arguments derived from "
            "the loss-outcome precedents in the retrieval set.\n\n"

            "Recommended next steps: (1) Commission expert witness briefing within 7 days, "
            "(2) File case management order request to set discovery timeline, "
            "(3) Depose key opposition witnesses before the 30-day cutoff, "
            "(4) Prepare settlement framework as contingency given the 24% settlement probability."
        )
        return strategy, insight, ["Evidence Gap", "Procedural Weakness"]
