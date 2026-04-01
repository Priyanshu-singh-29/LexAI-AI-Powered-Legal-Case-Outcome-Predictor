from __future__ import annotations
from pydantic import BaseModel, Field, validator
from typing import List, Optional, Literal
from datetime import datetime
import uuid


# ── Input ─────────────────────────────────────────────────────────
class CaseInput(BaseModel):
    title: Optional[str] = Field(None, max_length=200)
    caseType: str = Field(..., min_length=2, max_length=100)
    jurisdiction: str = Field(..., min_length=2, max_length=100)
    summary: str = Field(..., min_length=20, max_length=4000)
    evidenceQuality: int = Field(2, ge=0, le=4)
    oppositionStrength: int = Field(2, ge=0, le=4)
    caseAge: Optional[int] = Field(None, ge=0, le=600)
    hasExpert: bool = False
    priorConvictions: bool = False

    @validator("summary")
    def summary_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Summary cannot be blank.")
        return v.strip()


# ── Intermediate ──────────────────────────────────────────────────
class FactorScores(BaseModel):
    evidenceQuality: float = Field(..., ge=0.0, le=1.0)
    judgeAlignment: float = Field(..., ge=0.0, le=1.0)
    precedentDensity: float = Field(..., ge=0.0, le=1.0)
    oppositionStrength: float = Field(..., ge=0.0, le=1.0)
    jurisdictionalBias: float = Field(..., ge=0.0, le=1.0)


class Precedent(BaseModel):
    id: str
    title: str
    court: str
    year: int
    outcome: Literal["win", "loss", "settlement"]
    similarity: float = Field(..., ge=0.0, le=1.0)
    snippet: str
    citation: str


# ── Output ────────────────────────────────────────────────────────
class AnalysisResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    verdict: Literal["WIN", "LOSS", "SETTLEMENT"]
    probabilities: dict  # {win: float, loss: float, settlement: float}
    confidence: Literal["HIGH", "MEDIUM", "LOW"]
    factorScores: FactorScores
    keyInsight: str
    strategy: str
    riskTags: List[str]
    precedents: List[Precedent]
    latencyMs: int
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


# ── Other endpoints ───────────────────────────────────────────────
class StrategyRequest(BaseModel):
    case_id: str


class StrategyResponse(BaseModel):
    strategy: str


class FeedbackRequest(BaseModel):
    case_id: str
    rating: int = Field(..., ge=1, le=5)
    comments: Optional[str] = Field(None, max_length=2000)


class HistoryEntry(BaseModel):
    id: str
    caseTitle: Optional[str]
    caseType: str
    verdict: str
    timestamp: str
    confidence: str


class HistoryResponse(BaseModel):
    items: List[HistoryEntry]
    total: int
    page: int
    limit: int


class PDFExtractResponse(BaseModel):
    title: Optional[str]
    caseType: Optional[str]
    jurisdiction: Optional[str]
    summary: Optional[str]
