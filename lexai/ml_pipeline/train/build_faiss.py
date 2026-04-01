"""
build_faiss.py — Encode the full corpus and build the FAISS IVF+PQ index.

The index stores 384-dim SentenceTransformer embeddings for all 2.1M judgments.
IVF (Inverted File Index) + PQ (Product Quantization) compression enables:
  - Sub-100ms ANN search over 2.1M vectors
  - ~1.5 GB index size (vs ~3 GB for flat float32)

Usage:
    python train/build_faiss.py \
        --data data/processed/full_corpus.parquet \
        --output_dir models/ \
        --batch_size 512 \
        --nlist 4096 \
        --m 64
"""
import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

EMBED_DIM = 384  # all-MiniLM-L6-v2 output dimension


def encode_corpus(
    texts: list[str],
    model: SentenceTransformer,
    batch_size: int = 512,
) -> np.ndarray:
    """Encode all texts in batches, return (N, 384) float32 array."""
    all_embeds = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding"):
        batch = texts[i : i + batch_size]
        embeds = model.encode(
            batch,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        all_embeds.append(embeds.astype(np.float32))
    return np.vstack(all_embeds)


def build_ivfpq_index(
    embeddings: np.ndarray,
    nlist: int = 4096,
    m: int = 64,
    nbits: int = 8,
) -> faiss.Index:
    """
    Build IVF + PQ compressed FAISS index.
    nlist: number of Voronoi cells (clusters)
    m: number of sub-vectors for PQ (dim must be divisible by m)
    nbits: bits per sub-quantizer (8 → 256 centroids per sub-vector)
    """
    d = embeddings.shape[1]
    assert d % m == 0, f"Embedding dim {d} must be divisible by m={m}"

    quantizer = faiss.IndexFlatIP(d)  # inner product (cosine on normalized vecs)
    index = faiss.IndexIVFPQ(quantizer, d, nlist, m, nbits)

    # Use GPU for training if available
    try:
        res = faiss.StandardGpuResources()
        gpu_index = faiss.index_cpu_to_gpu(res, 0, index)
        logger.info("Training FAISS index on GPU…")
        gpu_index.train(embeddings)
        gpu_index.add(embeddings)
        index = faiss.index_gpu_to_cpu(gpu_index)
    except Exception:
        logger.info("GPU unavailable — training FAISS index on CPU (slower)…")
        index.train(embeddings)
        index.add(embeddings)

    index.nprobe = 64  # search 64 cells at query time (accuracy/speed tradeoff)
    return index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/full_corpus.parquet")
    parser.add_argument("--output_dir", default="models/")
    parser.add_argument("--model_name", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--nlist", type=int, default=4096)
    parser.add_argument("--m", type=int, default=64)
    parser.add_argument("--save_embeddings", action="store_true",
                        help="Also save raw embeddings for XGBoost training")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load corpus
    logger.info(f"Loading corpus from {args.data}…")
    df = pd.read_parquet(args.data)
    logger.info(f"Corpus size: {len(df):,} judgments")

    # Load SentenceTransformer
    logger.info(f"Loading model: {args.model_name}")
    model = SentenceTransformer(args.model_name)

    # Encode
    logger.info("Encoding corpus…")
    texts = df["text_clean"].fillna("").tolist()
    embeddings = encode_corpus(texts, model, args.batch_size)
    logger.info(f"Embeddings shape: {embeddings.shape}")

    # Save raw embeddings if requested (used by XGBoost training)
    if args.save_embeddings:
        embed_path = output_dir / "corpus_embeddings.npy"
        np.save(embed_path, embeddings)
        logger.info(f"Raw embeddings saved → {embed_path}")

    # Build FAISS index
    logger.info(f"Building IVF+PQ index (nlist={args.nlist}, m={args.m})…")
    index = build_ivfpq_index(embeddings, args.nlist, args.m)
    logger.info(f"Index total vectors: {index.ntotal:,}")

    # Save index
    index_path = output_dir / "faiss.index"
    faiss.write_index(index, str(index_path))
    logger.info(f"FAISS index saved → {index_path}")

    # Build and save metadata (parallel to index positions)
    meta = []
    for i, row in df.iterrows():
        meta.append({
            "id": row["id"],
            "title": row["title"],
            "court": row["court"],
            "year": int(row["year"]),
            "outcome": row["outcome"],
            "citation": row["citation"],
            "snippet": row["snippet"][:500],
            "jurisdiction": row["jurisdiction"],
        })

    meta_path = output_dir / "faiss_meta.pkl"
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    logger.info(f"Metadata saved → {meta_path} ({len(meta):,} entries)")

    # Quick sanity search
    test_vec = embeddings[0:1]
    D, I = index.search(test_vec, 5)
    logger.info(f"Sanity check — top-5 distances for record 0: {D[0].tolist()}")
    logger.info("FAISS build complete ✓")


if __name__ == "__main__":
    main()
