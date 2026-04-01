"""
ModelLoader — singleton that loads Legal-BERT, SentenceTransformer,
XGBoost ensemble, and FAISS index into memory at startup.
When USE_MOCK_MODELS=True all methods return dummy tensors / mock data.
"""
from __future__ import annotations
import pickle
import logging
from pathlib import Path
from typing import Optional
import numpy as np

log = logging.getLogger(__name__)


class _Models:
    def __init__(self):
        self.bert_tokenizer = None
        self.bert_model = None
        self.sentence_encoder = None
        self.xgb_model = None
        self.faiss_index = None
        self.faiss_meta: list = []

    # ── BERT embedding (Legal-BERT) ──────────────────────────────
    def bert_encode(self, text: str) -> np.ndarray:
        if self.bert_model is None:
            return np.random.randn(768).astype(np.float32)
        import torch
        inputs = self.bert_tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        with torch.no_grad():
            outputs = self.bert_model(**inputs)
        return outputs.last_hidden_state[:, 0, :].squeeze().numpy()

    # ── SentenceTransformer embedding (for FAISS queries) ────────
    def sentence_encode(self, text: str) -> np.ndarray:
        if self.sentence_encoder is None:
            return np.random.randn(384).astype(np.float32)
        return self.sentence_encoder.encode(text, normalize_embeddings=True)

    # ── XGBoost prediction ───────────────────────────────────────
    def xgb_predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.xgb_model is None:
            # Return plausible mock softmax probabilities
            raw = np.random.dirichlet([3, 1.5, 1])  # biased toward win
            return raw.reshape(1, -1)
        import xgboost as xgb
        dmatrix = xgb.DMatrix(features)
        return self.xgb_model.predict(dmatrix)


class ModelLoader:
    _instance: Optional[_Models] = None

    @classmethod
    def load_all(cls) -> None:
        from app.core.config import settings
        cls._instance = _Models()

        if settings.USE_MOCK_MODELS:
            log.info("USE_MOCK_MODELS=True — skipping real model loading.")
            return

        log.info("Loading Legal-BERT…")
        cls._load_bert(settings.BERT_MODEL_PATH)

        log.info("Loading SentenceTransformer…")
        cls._load_sentence_encoder()

        log.info("Loading XGBoost ensemble…")
        cls._load_xgboost(settings.XGBOOST_MODEL_PATH)

        log.info("Loading FAISS index…")
        cls._load_faiss(settings.FAISS_INDEX_PATH, settings.FAISS_METADATA_PATH)

        log.info("All models loaded.")

    @classmethod
    def _load_bert(cls, model_path: str) -> None:
        try:
            from transformers import AutoTokenizer, AutoModel
            p = Path(model_path)
            source = str(p) if p.exists() else "nlpaueb/legal-bert-base-uncased"
            cls._instance.bert_tokenizer = AutoTokenizer.from_pretrained(source)
            cls._instance.bert_model = AutoModel.from_pretrained(source)
            cls._instance.bert_model.eval()
        except Exception as e:
            log.warning(f"BERT load failed ({e}) — using random embeddings.")

    @classmethod
    def _load_sentence_encoder(cls) -> None:
        try:
            from sentence_transformers import SentenceTransformer
            cls._instance.sentence_encoder = SentenceTransformer(
                "sentence-transformers/all-MiniLM-L6-v2"
            )
        except Exception as e:
            log.warning(f"SentenceTransformer load failed ({e}).")

    @classmethod
    def _load_xgboost(cls, model_path: str) -> None:
        try:
            import xgboost as xgb
            p = Path(model_path)
            if p.exists():
                m = xgb.Booster()
                m.load_model(str(p))
                cls._instance.xgb_model = m
            else:
                log.warning(f"XGBoost model not found at {model_path}.")
        except Exception as e:
            log.warning(f"XGBoost load failed ({e}).")

    @classmethod
    def _load_faiss(cls, index_path: str, meta_path: str) -> None:
        try:
            import faiss
            ip = Path(index_path)
            mp = Path(meta_path)
            if ip.exists() and mp.exists():
                cls._instance.faiss_index = faiss.read_index(str(ip))
                with open(mp, "rb") as f:
                    cls._instance.faiss_meta = pickle.load(f)
            else:
                log.warning(f"FAISS index not found at {index_path}.")
        except Exception as e:
            log.warning(f"FAISS load failed ({e}).")

    @classmethod
    def get(cls) -> _Models:
        if cls._instance is None:
            cls._instance = _Models()
        return cls._instance
