"""
tests/ — LexAI Backend Test Suite

Run: cd backend && pytest tests/ -v
"""
import pytest
import asyncio
from unittest.mock import patch, MagicMock, AsyncMock
from fastapi.testclient import TestClient

# Patch model loader before importing app
with patch("app.ml.loader.ModelLoader.load_all"):
    from app.main import app
    from app.models.schemas import CaseInput, AnalysisResult, FactorScores, Precedent

client = TestClient(app)

# ── Sample fixtures ───────────────────────────────────────────────
SAMPLE_INPUT = {
    "title": "State v. Test — IPC 302",
    "caseType": "Criminal — Theft / Robbery",
    "jurisdiction": "India — Supreme Court",
    "summary": "The accused was charged under IPC Section 302 for alleged murder. "
               "The prosecution relies primarily on circumstantial evidence and one eyewitness. "
               "Defense contests chain of custody and eyewitness credibility.",
    "evidenceQuality": 3,
    "oppositionStrength": 2,
    "caseAge": 18,
    "hasExpert": True,
    "priorConvictions": False,
}

MOCK_RESULT = {
    "id": "test-uuid-1234",
    "verdict": "WIN",
    "probabilities": {"win": 0.62, "settlement": 0.24, "loss": 0.14},
    "confidence": "HIGH",
    "factorScores": {
        "evidenceQuality": 0.78,
        "judgeAlignment": 0.65,
        "precedentDensity": 0.82,
        "oppositionStrength": 0.45,
        "jurisdictionalBias": 0.60,
    },
    "keyInsight": "Strong evidentiary posture with favorable precedent density.",
    "strategy": "Para 1.\n\nPara 2.\n\nPara 3.\n\nPara 4.",
    "riskTags": ["Evidence Gap", "Procedural Weakness"],
    "precedents": [],
    "latencyMs": 1420,
    "timestamp": "2025-01-01T00:00:00",
}


# ── Health check ──────────────────────────────────────────────────
def test_health():
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "timestamp" in data


# ── Schema validation ─────────────────────────────────────────────
def test_case_input_valid():
    ci = CaseInput(**SAMPLE_INPUT)
    assert ci.caseType == "Criminal — Theft / Robbery"
    assert ci.evidenceQuality == 3


def test_case_input_missing_required():
    with pytest.raises(Exception):
        CaseInput(caseType="Criminal", jurisdiction="India")


def test_case_input_summary_too_short():
    with pytest.raises(Exception):
        CaseInput(**{**SAMPLE_INPUT, "summary": "short"})


# ── Analyze endpoint (mocked pipeline) ───────────────────────────
@patch("app.api.analyze.RetrievalService.retrieve", new_callable=AsyncMock)
@patch("app.api.analyze.PredictionService.predict", new_callable=AsyncMock)
@patch("app.api.analyze.StrategyService.generate", new_callable=AsyncMock)
@patch("app.api.analyze.save_analysis", new_callable=AsyncMock)
def test_analyze_endpoint(mock_save, mock_strategy, mock_predict, mock_retrieve):
    mock_retrieve.return_value = []
    mock_predict.return_value = MagicMock(
        verdict="WIN",
        probabilities={"win": 0.62, "settlement": 0.24, "loss": 0.14},
        confidence="HIGH",
        factorScores=FactorScores(
            evidenceQuality=0.78,
            judgeAlignment=0.65,
            precedentDensity=0.82,
            oppositionStrength=0.45,
            jurisdictionalBias=0.60,
        ),
    )
    mock_strategy.return_value = ("Strategy text.", "Key insight.", ["Evidence Gap"])
    mock_save.return_value = None

    response = client.post("/api/v1/analyze", json=SAMPLE_INPUT)
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] == "WIN"
    assert "probabilities" in data
    assert data["probabilities"]["win"] == pytest.approx(0.62)
    assert "factorScores" in data
    assert "strategy" in data


def test_analyze_missing_summary():
    bad_input = {**SAMPLE_INPUT, "summary": "hi"}
    response = client.post("/api/v1/analyze", json=bad_input)
    assert response.status_code == 422


def test_analyze_missing_jurisdiction():
    bad_input = {k: v for k, v in SAMPLE_INPUT.items() if k != "jurisdiction"}
    response = client.post("/api/v1/analyze", json=bad_input)
    assert response.status_code == 422


# ── Precedent search (mocked) ────────────────────────────────────
@patch("app.api._routes.RetrievalService.retrieve", new_callable=AsyncMock)
def test_precedents_search(mock_retrieve):
    mock_retrieve.return_value = [
        Precedent(
            id="p1", title="Test Case", court="India — Supreme Court",
            year=2020, outcome="win", similarity=0.92,
            snippet="Sample snippet.", citation="[2020] SC 001",
        )
    ]
    response = client.get("/api/v1/precedents?q=murder+appeal+india")
    assert response.status_code == 200
    data = response.json()
    assert len(data) >= 1
    assert data[0]["outcome"] == "win"


def test_precedents_search_too_short():
    response = client.get("/api/v1/precedents?q=ab")
    assert response.status_code == 422


# ── Feedback endpoint ────────────────────────────────────────────
@patch("app.api._routes.save_feedback", new_callable=AsyncMock)
def test_feedback(mock_save):
    mock_save.return_value = None
    response = client.post("/api/v1/feedback", json={
        "case_id": "test-uuid-1234",
        "rating": 4,
        "comments": "Prediction was accurate.",
    })
    assert response.status_code == 200
    assert response.json()["status"] == "recorded"


def test_feedback_invalid_rating():
    response = client.post("/api/v1/feedback", json={
        "case_id": "test-id",
        "rating": 7,  # > 5
    })
    assert response.status_code == 422


# ── GDPR delete ──────────────────────────────────────────────────
@patch("app.api._routes.hard_delete_case", new_callable=AsyncMock)
def test_delete_case(mock_delete):
    mock_delete.return_value = True
    response = client.delete("/api/v1/case/test-uuid-1234")
    assert response.status_code == 200
    assert response.json()["status"] == "deleted"


@patch("app.api._routes.hard_delete_case", new_callable=AsyncMock)
def test_delete_nonexistent_case(mock_delete):
    mock_delete.return_value = False
    response = client.delete("/api/v1/case/nonexistent-id")
    assert response.status_code == 404
