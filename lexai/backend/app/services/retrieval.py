"""
Retrieval Service — Layer 3 of the LexAI pipeline.

Encodes the case summary with SentenceTransformers and performs
approximate nearest-neighbor search via FAISS (IVF+PQ) over 2.1M
indexed judgment embeddings.
"""
from __future__ import annotations
import asyncio
import pickle
from typing import List
import numpy as np
from app.models.schemas import Precedent
from app.ml.loader import ModelLoader
from app.core.config import settings


class RetrievalService:

    async def retrieve(self, query: str, top_k: int = 50) -> List[Precedent]:
        if settings.USE_MOCK_MODELS:
            return self._mock_precedents(top_k)

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self._retrieve_sync, query, top_k)

    def _retrieve_sync(self, query: str, top_k: int) -> List[Precedent]:
        models = ModelLoader.get()

        # 1. Encode query
        query_vec = models.sentence_encode(query)  # (384,) float32
        query_vec = query_vec.reshape(1, -1).astype(np.float32)

        # 2. FAISS ANN search
        distances, indices = models.faiss_index.search(query_vec, top_k)

        # 3. Load metadata and build Precedent objects
        precedents: List[Precedent] = []
        meta = models.faiss_meta  # list[dict]

        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0 or idx >= len(meta):
                continue
            m = meta[idx]
            similarity = float(1.0 / (1.0 + dist))  # convert L2 distance to similarity

            precedents.append(
                Precedent(
                    id=m["id"],
                    title=m["title"],
                    court=m["court"],
                    year=m["year"],
                    outcome=m["outcome"],
                    similarity=round(min(similarity, 1.0), 4),
                    snippet=m["snippet"],
                    citation=m["citation"],
                )
            )

        # Sort by similarity descending
        precedents.sort(key=lambda p: p.similarity, reverse=True)
        return precedents

    def _mock_precedents(self, top_k: int) -> List[Precedent]:
        MOCK = [
            {"title": "State v. Kumar — IPC 302 Murder Acquittal", "court": "India — Supreme Court", "year": 2021, "outcome": "win", "citation": "[2021] SC 1458"},
            {"title": "People v. Richardson — Federal Drug Conspiracy", "court": "US — 9th Circuit", "year": 2019, "outcome": "settlement", "citation": "9th Cir. 2019-05821"},
            {"title": "R v. Thompson — Grievous Bodily Harm", "court": "UK — Court of Appeal", "year": 2020, "outcome": "loss", "citation": "[2020] EWCA Crim 554"},
            {"title": "Sharma v. Mehta — Civil Contract Breach", "court": "India — Delhi High Court", "year": 2022, "outcome": "win", "citation": "[2022] DHC 3301"},
            {"title": "ABC Corp v. XYZ Ltd — Patent Infringement", "court": "US — District Court SDNY", "year": 2023, "outcome": "settlement", "citation": "SDNY 2023-cv-0441"},
        ]
        results = []
        for i, m in enumerate((MOCK * 10)[:top_k]):
            results.append(
                Precedent(
                    id=f"mock-{i:03d}",
                    title=m["title"],
                    court=m["court"],
                    year=m["year"],
                    outcome=m["outcome"],
                    similarity=round(0.95 - i * 0.012, 4),
                    snippet="The court held that the evidence presented was insufficient to establish guilt beyond reasonable doubt. The defense successfully argued procedural violations and chain-of-custody issues with the prosecution's key exhibits.",
                    citation=m["citation"],
                )
            )
        return results
