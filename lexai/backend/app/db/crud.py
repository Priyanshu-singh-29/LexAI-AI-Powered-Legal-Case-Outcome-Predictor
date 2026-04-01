"""
CRUD helpers for async SQLAlchemy operations.
"""
from __future__ import annotations
import hashlib
from typing import Optional, Tuple, List
from sqlalchemy import select, delete, func
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Analysis, Feedback
from app.models.schemas import CaseInput, AnalysisResult, HistoryEntry


async def save_analysis(
    db: AsyncSession, case_input: CaseInput, result: AnalysisResult
) -> Analysis:
    summary_hash = hashlib.sha256(case_input.summary.encode()).hexdigest()
    record = Analysis(
        id=result.id,
        case_title=case_input.title,
        case_type=case_input.caseType,
        jurisdiction=case_input.jurisdiction,
        summary_hash=summary_hash,
        verdict=result.verdict,
        confidence=result.confidence,
        probabilities=result.probabilities,
        factor_scores=result.factorScores.model_dump(),
        latency_ms=result.latencyMs,
        input_json=case_input.model_dump(),
        strategy=result.strategy,
        key_insight=result.keyInsight,
        risk_tags=result.riskTags,
    )
    db.add(record)
    await db.flush()
    return record


async def get_analysis_by_id(db: AsyncSession, case_id: str) -> Optional[Analysis]:
    result = await db.execute(select(Analysis).where(Analysis.id == case_id))
    return result.scalar_one_or_none()


async def list_analyses(
    db: AsyncSession, page: int = 1, limit: int = 20
) -> Tuple[List[HistoryEntry], int]:
    offset = (page - 1) * limit
    total_result = await db.execute(select(func.count()).select_from(Analysis))
    total = total_result.scalar_one()
    rows = await db.execute(
        select(Analysis).order_by(Analysis.created_at.desc()).offset(offset).limit(limit)
    )
    analyses = rows.scalars().all()
    items = [
        HistoryEntry(
            id=a.id,
            caseTitle=a.case_title or "Untitled Case",
            caseType=a.case_type,
            verdict=a.verdict,
            timestamp=a.created_at.isoformat(),
            confidence=a.confidence,
        )
        for a in analyses
    ]
    return items, total


async def save_feedback(
    db: AsyncSession, case_id: str, rating: int, comments: Optional[str] = None
) -> Feedback:
    feedback = Feedback(case_id=case_id, rating=rating, comments=comments)
    db.add(feedback)
    await db.flush()
    return feedback


async def hard_delete_case(db: AsyncSession, case_id: str) -> bool:
    await db.execute(delete(Feedback).where(Feedback.case_id == case_id))
    result = await db.execute(delete(Analysis).where(Analysis.id == case_id))
    return result.rowcount > 0
