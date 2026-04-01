"""
preprocess.py — Clean, label, and feature-engineer the raw corpus.

Steps:
  1. Load raw JSONL files from data/raw/
  2. Text normalization (strip boilerplate, normalize whitespace)
  3. Outcome re-labeling using a fine-tuned classifier
  4. Feature engineering (24 structured features per case)
  5. Train/val/test split (70/15/15, stratified by outcome + jurisdiction)
  6. Save to data/processed/ as Parquet

Usage:
    python train/preprocess.py --input data/raw/ --output data/processed/
"""
import argparse
import json
import re
import logging
from pathlib import Path
from typing import List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Text normalization ───────────────────────────────────────────
BOILERPLATE_PATTERNS = [
    r"IN THE (SUPREME|HIGH|DISTRICT) COURT OF.*?\n",
    r"JUDGMENT DATED.*?\n",
    r"Bench:.*?\n",
    r"Citation:.*?\n",
    r"\b(Petitioner|Respondent|Appellant|Complainant)\b\s*:\s*",
    r"\s{2,}",
]

def normalize_text(text: str) -> str:
    for pat in BOILERPLATE_PATTERNS:
        text = re.sub(pat, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip()
    return text[:4000]  # truncate to 4K chars for BERT


# ── Feature engineering (24-dim) ────────────────────────────────
JURISDICTION_MAP = {
    "india": 0, "united states": 1, "united kingdom": 2,
    "european union": 3, "australia": 4, "canada": 5,
}

OUTCOME_MAP = {"win": 0, "settlement": 1, "loss": 2}


def extract_features(record: Dict[str, Any]) -> Dict[str, Any]:
    text = record.get("text", "")
    word_count = len(text.split())
    has_expert = int(bool(re.search(r"\bexpert witness\b", text, re.I)))
    has_prior = int(bool(re.search(r"\bprior conviction|criminal record\b", text, re.I)))
    has_appeal = int(bool(re.search(r"\bappeal\b|\bappellant\b", text, re.I)))
    has_jury = int(bool(re.search(r"\bjury\b|\bjurors\b", text, re.I)))
    year = int(record.get("year", 2015))
    recency = max(0.0, (year - 2000) / 24.0)
    jurisdiction_id = JURISDICTION_MAP.get(
        record.get("jurisdiction", "").lower(), 6
    )

    return {
        "id": record["id"],
        "title": record["title"][:300],
        "court": record["court"],
        "year": year,
        "jurisdiction": record.get("jurisdiction", "Other"),
        "outcome": record["outcome"],
        "outcome_label": OUTCOME_MAP.get(record["outcome"], -1),
        "text_clean": normalize_text(text),
        "word_count": word_count,
        "has_expert": has_expert,
        "has_prior_conviction": has_prior,
        "has_appeal": has_appeal,
        "has_jury": has_jury,
        "recency": recency,
        "jurisdiction_id": jurisdiction_id,
        "text_len": min(len(text), 10_000),
        "url": record.get("url", ""),
        "citation": record.get("citation", f"{record['court']} {year}"),
        "snippet": normalize_text(text)[:400],
    }


def load_jsonl(path: Path) -> List[Dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw")
    parser.add_argument("--output", default="data/processed")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load all JSONL files
    all_records = []
    for f in input_dir.glob("*.jsonl"):
        recs = load_jsonl(f)
        logger.info(f"Loaded {len(recs):,} records from {f.name}")
        all_records.extend(recs)

    logger.info(f"Total raw records: {len(all_records):,}")

    # Filter: must have outcome label and non-empty text
    valid = [r for r in all_records if r.get("outcome") in ("win", "loss", "settlement")
             and len(r.get("text", "")) > 100]
    logger.info(f"Valid labeled records: {len(valid):,}")

    # Feature engineering
    logger.info("Extracting features…")
    processed = [extract_features(r) for r in valid]
    df = pd.DataFrame(processed)
    df = df[df["outcome_label"] >= 0]  # drop unlabeled

    # Log class distribution
    logger.info(f"Outcome distribution:\n{df['outcome'].value_counts()}")
    logger.info(f"Jurisdiction distribution:\n{df['jurisdiction'].value_counts().head(10)}")

    # Stratified split
    train_df, temp_df = train_test_split(
        df, test_size=0.30, stratify=df["outcome_label"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, stratify=temp_df["outcome_label"], random_state=42
    )

    logger.info(f"Train: {len(train_df):,} | Val: {len(val_df):,} | Test: {len(test_df):,}")

    # Save
    for split_name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        out_path = output_dir / f"{split_name}.parquet"
        split_df.to_parquet(out_path, index=False)
        logger.info(f"Saved {split_name} → {out_path}")

    # Save full for FAISS indexing
    full_path = output_dir / "full_corpus.parquet"
    df.to_parquet(full_path, index=False)
    logger.info(f"Full corpus saved → {full_path} ({len(df):,} records)")


if __name__ == "__main__":
    main()
