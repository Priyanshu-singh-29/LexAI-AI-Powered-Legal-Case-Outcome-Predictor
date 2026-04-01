from sqlalchemy import String, Integer, Float, Boolean, DateTime, JSON, Text, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.sql import func
from app.db.session import Base
import uuid


def new_uuid() -> str:
    return str(uuid.uuid4())


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_title: Mapped[str | None] = mapped_column(String(200))
    case_type: Mapped[str] = mapped_column(String(100))
    jurisdiction: Mapped[str] = mapped_column(String(100))
    summary_hash: Mapped[str] = mapped_column(String(64))   # SHA-256 of summary
    verdict: Mapped[str] = mapped_column(String(20))
    confidence: Mapped[str] = mapped_column(String(10))
    probabilities: Mapped[dict] = mapped_column(JSON)
    factor_scores: Mapped[dict] = mapped_column(JSON)
    latency_ms: Mapped[int] = mapped_column(Integer)
    input_json: Mapped[dict] = mapped_column(JSON)          # Full CaseInput
    strategy: Mapped[str] = mapped_column(Text)
    key_insight: Mapped[str] = mapped_column(Text)
    risk_tags: Mapped[list] = mapped_column(JSON)
    created_at: Mapped[DateTime] = mapped_column(DateTime, server_default=func.now())

    feedbacks: Mapped[list["Feedback"]] = relationship(back_populates="analysis")


class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    case_id: Mapped[str] = mapped_column(String(36), ForeignKey("analyses.id"))
    rating: Mapped[int] = mapped_column(Integer)
    comments: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[DateTime] = mapped_column(DateTime, server_default=func.now())

    analysis: Mapped["Analysis"] = relationship(back_populates="feedbacks")


class JudgmentIndex(Base):
    """Metadata mirror of FAISS index entries, stored in Postgres for filtering."""
    __tablename__ = "judgment_index"

    id: Mapped[str] = mapped_column(String(36), primary_key=True)
    title: Mapped[str] = mapped_column(String(500))
    court: Mapped[str] = mapped_column(String(200))
    year: Mapped[int] = mapped_column(Integer)
    outcome: Mapped[str] = mapped_column(String(20))
    citation: Mapped[str] = mapped_column(String(300))
    snippet: Mapped[str] = mapped_column(Text)
    jurisdiction: Mapped[str] = mapped_column(String(100))
    case_type: Mapped[str | None] = mapped_column(String(100))
    faiss_idx: Mapped[int] = mapped_column(Integer, unique=True)
