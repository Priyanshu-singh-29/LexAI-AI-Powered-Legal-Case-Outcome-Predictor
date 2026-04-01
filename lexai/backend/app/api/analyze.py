import time
from fastapi import APIRouter, Depends, HTTPException
from app.models.schemas import CaseInput, AnalysisResult
from app.services.prediction import PredictionService
from app.services.retrieval import RetrievalService
from app.services.strategy import StrategyService
from app.db.session import get_db
from sqlalchemy.ext.asyncio import AsyncSession

router = APIRouter()


@router.post("/analyze", response_model=AnalysisResult)
async def analyze_case(
    payload: CaseInput,
    db: AsyncSession = Depends(get_db),
) -> AnalysisResult:
    """
    Full six-layer analysis pipeline:
    1. Input validation (Pydantic)
    2. BERT embedding
    3. FAISS retrieval → top-50 precedents
    4. XGBoost prediction → probabilities + factor scores
    5. Claude strategy generation (RAG-grounded)
    6. Persist + return structured result
    """
    t0 = time.perf_counter()

    try:
        # Layer 3 — Semantic retrieval
        retrieval_svc = RetrievalService()
        precedents = await retrieval_svc.retrieve(payload.summary, top_k=50)

        # Layer 4 — Prediction
        pred_svc = PredictionService()
        prediction = await pred_svc.predict(payload, precedents)

        # Layer 5 — Strategy generation
        strat_svc = StrategyService()
        strategy_text, key_insight, risk_tags = await strat_svc.generate(
            payload, prediction, precedents[:10]
        )

        latency_ms = int((time.perf_counter() - t0) * 1000)

        result = AnalysisResult(
            verdict=prediction.verdict,
            probabilities=prediction.probabilities,
            confidence=prediction.confidence,
            factorScores=prediction.factorScores,
            keyInsight=key_insight,
            strategy=strategy_text,
            riskTags=risk_tags,
            precedents=precedents[:50],
            latencyMs=latency_ms,
        )

        # Persist to DB
        from app.db.crud import save_analysis
        await save_analysis(db, payload, result)

        return result

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
