"""Initial schema — analyses, feedback, judgment_index

Revision ID: 0001_initial
Revises:
Create Date: 2025-01-01 00:00:00
"""
from alembic import op
import sqlalchemy as sa

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "analyses",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("case_title", sa.String(200), nullable=True),
        sa.Column("case_type", sa.String(100), nullable=False),
        sa.Column("jurisdiction", sa.String(100), nullable=False),
        sa.Column("summary_hash", sa.String(64), nullable=False),
        sa.Column("verdict", sa.String(20), nullable=False),
        sa.Column("confidence", sa.String(10), nullable=False),
        sa.Column("probabilities", sa.JSON, nullable=False),
        sa.Column("factor_scores", sa.JSON, nullable=False),
        sa.Column("latency_ms", sa.Integer, nullable=False),
        sa.Column("input_json", sa.JSON, nullable=False),
        sa.Column("strategy", sa.Text, nullable=False),
        sa.Column("key_insight", sa.Text, nullable=False),
        sa.Column("risk_tags", sa.JSON, nullable=False),
        sa.Column("created_at", sa.DateTime, server_default=sa.func.now()),
    )
    op.create_index("ix_analyses_case_type", "analyses", ["case_type"])
    op.create_index("ix_analyses_created_at", "analyses", ["created_at"])

    op.create_table(
        "feedback",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("case_id", sa.String(36), sa.ForeignKey("analyses.id"), nullable=False),
        sa.Column("rating", sa.Integer, nullable=False),
        sa.Column("comments", sa.Text, nullable=True),
        sa.Column("created_at", sa.DateTime, server_default=sa.func.now()),
    )

    op.create_table(
        "judgment_index",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("title", sa.String(500), nullable=False),
        sa.Column("court", sa.String(200), nullable=False),
        sa.Column("year", sa.Integer, nullable=False),
        sa.Column("outcome", sa.String(20), nullable=False),
        sa.Column("citation", sa.String(300), nullable=False),
        sa.Column("snippet", sa.Text, nullable=False),
        sa.Column("jurisdiction", sa.String(100), nullable=False),
        sa.Column("case_type", sa.String(100), nullable=True),
        sa.Column("faiss_idx", sa.Integer, nullable=False, unique=True),
    )
    op.create_index("ix_judgment_jurisdiction", "judgment_index", ["jurisdiction"])
    op.create_index("ix_judgment_outcome", "judgment_index", ["outcome"])
    op.create_index("ix_judgment_year", "judgment_index", ["year"])


def downgrade() -> None:
    op.drop_table("feedback")
    op.drop_table("judgment_index")
    op.drop_table("analyses")
