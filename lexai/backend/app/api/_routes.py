from fastapi import APIRouter, File, UploadFile, HTTPException, Depends, Query
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.schemas import (
    StrategyRequest, StrategyResponse, FeedbackRequest,
    HistoryResponse, PDFExtractResponse, Precedent,
)
from app.db.session import get_db
import io

# ── Upload router ─────────────────────────────────────────────────
upload_router = APIRouter()

@upload_router.post("/upload-pdf", response_model=PDFExtractResponse)
async def upload_pdf(file: UploadFile = File(...)):
    """Extract case metadata from uploaded PDF using PyMuPDF."""
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Only PDF files are accepted.")

    contents = await file.read()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(400, "File exceeds 10 MB limit.")

    try:
        import fitz  # PyMuPDF
        doc = fitz.open(stream=contents, filetype="pdf")
        text = "\n".join(page.get_text() for page in doc)
        doc.close()
    except Exception as e:
        raise HTTPException(422, f"PDF extraction failed: {e}")

    # Heuristic extraction — replace with fine-tuned NER in production
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    title = lines[0][:200] if lines else None
    summary = " ".join(lines[:30])[:2000]

    return PDFExtractResponse(
        title=title,
        caseType=None,       # Requires NER classifier
        jurisdiction=None,   # Requires jurisdiction classifier
        summary=summary,
    )


# ── Precedents router ────────────────────────────────────────────
precedents_router = APIRouter()

@precedents_router.get("/precedents", response_model=list[Precedent])
async def search_precedents(q: str = Query(..., min_length=3)):
    """Semantic precedent search (standalone — not tied to a full analysis)."""
    from app.services.retrieval import RetrievalService
    svc = RetrievalService()
    results = await svc.retrieve(q, top_k=20)
    return results


# ── Strategy router ──────────────────────────────────────────────
strategy_router = APIRouter()

@strategy_router.post("/strategy/generate", response_model=StrategyResponse)
async def regenerate_strategy(
    payload: StrategyRequest,
    db: AsyncSession = Depends(get_db),
):
    """Regenerate strategy for an existing case analysis."""
    from app.db.crud import get_analysis_by_id
    record = await get_analysis_by_id(db, payload.case_id)
    if not record:
        raise HTTPException(404, "Case not found.")

    from app.services.strategy import StrategyService
    from app.services.retrieval import RetrievalService
    from app.services.prediction import PredictionService
    from app.models.schemas import CaseInput

    case_input = CaseInput(**record.input_json)
    retrieval = RetrievalService()
    precedents = await retrieval.retrieve(case_input.summary, top_k=10)

    svc = StrategyService()
    from app.services.prediction import PredictionOutput, FactorScores
    mock_pred = PredictionOutput(
        verdict=record.verdict,
        probabilities=record.probabilities,
        confidence=record.confidence,
        factorScores=FactorScores(**record.factor_scores),
    )
    strategy, _, _ = await svc.generate(case_input, mock_pred, precedents)

    return StrategyResponse(strategy=strategy)


# ── Feedback router ──────────────────────────────────────────────
feedback_router = APIRouter()

@feedback_router.post("/feedback")
async def submit_feedback(
    payload: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
):
    from app.db.crud import save_feedback
    await save_feedback(db, payload.case_id, payload.rating, payload.comments)
    return {"status": "recorded"}


# ── History router ───────────────────────────────────────────────
history_router = APIRouter()

@history_router.get("/history", response_model=HistoryResponse)
async def get_history(
    page: int = Query(1, ge=1),
    limit: int = Query(20, ge=1, le=100),
    db: AsyncSession = Depends(get_db),
):
    from app.db.crud import list_analyses
    items, total = await list_analyses(db, page, limit)
    return HistoryResponse(items=items, total=total, page=page, limit=limit)

@history_router.delete("/case/{case_id}")
async def delete_case(case_id: str, db: AsyncSession = Depends(get_db)):
    """GDPR hard-delete of all case data."""
    from app.db.crud import hard_delete_case
    deleted = await hard_delete_case(db, case_id)
    if not deleted:
        raise HTTPException(404, "Case not found.")
    return {"status": "deleted", "case_id": case_id}
