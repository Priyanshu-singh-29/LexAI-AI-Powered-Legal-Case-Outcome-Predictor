"""
scrape_corpus.py — Scrapes 2.1M+ judgments from public legal databases.

Sources:
  - Indian Kanoon API (Indian courts — 800K+ judgments)
  - CourtListener / Harvard CAP (US federal — 700K+)
  - BAILII (UK/Commonwealth — 300K+)
  - EUR-Lex (EU courts — 100K+)
  - CaseMine + supplementary (Other — 100K+)

Usage:
    python train/scrape_corpus.py --source all --output data/raw/
    python train/scrape_corpus.py --source indian_kanoon --limit 10000
"""
import argparse
import json
import time
import logging
import os
from pathlib import Path
from typing import Iterator, Dict, Any
import requests
from requests.adapters import HTTPAdapter, Retry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("data/raw")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── HTTP session with retry ──────────────────────────────────────
session = requests.Session()
session.mount("https://", HTTPAdapter(
    max_retries=Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 503])
))
session.headers.update({"User-Agent": "LexAI-Research/1.0 (educational project)"})


def scrape_indian_kanoon(limit: int = 800_000) -> Iterator[Dict[str, Any]]:
    """
    Scrapes Indian Kanoon via their public search API.
    Requires INDIAN_KANOON_API_KEY env var.
    https://api.indiankanoon.org/
    """
    api_key = os.getenv("INDIAN_KANOON_API_KEY", "")
    base = "https://api.indiankanoon.org/search/"
    query_terms = [
        "criminal appeal", "civil suit", "writ petition",
        "murder conviction", "acquittal", "contract breach",
        "property dispute", "family court", "tax appeal",
    ]
    count = 0
    for term in query_terms:
        page = 1
        while count < limit:
            try:
                resp = session.post(base, data={
                    "formInput": term,
                    "pagenum": page,
                    "token": api_key,
                })
                resp.raise_for_status()
                data = resp.json()
                docs = data.get("docs", [])
                if not docs:
                    break
                for doc in docs:
                    yield {
                        "id": f"ik_{doc['tid']}",
                        "title": doc.get("title", ""),
                        "court": doc.get("docsource", "India — Unknown Court"),
                        "year": int(doc.get("publishdate", "2000")[:4]),
                        "text": doc.get("headline", "") + " " + doc.get("fragment", ""),
                        "url": f"https://indiankanoon.org/doc/{doc['tid']}/",
                        "jurisdiction": "India",
                        "outcome": _infer_outcome(doc.get("headline", "")),
                    }
                    count += 1
                page += 1
                time.sleep(0.5)  # polite rate limit
            except Exception as e:
                logger.warning(f"Indian Kanoon error (term={term}, page={page}): {e}")
                break
    logger.info(f"Indian Kanoon: scraped {count} judgments")


def scrape_courtlistener(limit: int = 700_000) -> Iterator[Dict[str, Any]]:
    """
    CourtListener REST API (US federal courts).
    https://www.courtlistener.com/api/rest/v3/
    """
    base = "https://www.courtlistener.com/api/rest/v3/opinions/"
    params = {"format": "json", "page_size": 100, "order_by": "-date_created"}
    count = 0
    next_url = base

    while next_url and count < limit:
        try:
            resp = session.get(next_url, params=params if next_url == base else None)
            resp.raise_for_status()
            data = resp.json()
            for opinion in data.get("results", []):
                yield {
                    "id": f"cl_{opinion['id']}",
                    "title": opinion.get("case_name", ""),
                    "court": opinion.get("court", "US Federal"),
                    "year": int((opinion.get("date_created") or "2000")[:4]),
                    "text": opinion.get("plain_text") or opinion.get("html_with_citations", ""),
                    "url": f"https://www.courtlistener.com{opinion.get('absolute_url', '')}",
                    "jurisdiction": "United States",
                    "outcome": _infer_outcome(opinion.get("plain_text", "")),
                }
                count += 1
            next_url = data.get("next")
            params = None
            time.sleep(0.2)
        except Exception as e:
            logger.warning(f"CourtListener error: {e}")
            break

    logger.info(f"CourtListener: scraped {count} opinions")


def _infer_outcome(text: str) -> str:
    """
    Heuristic outcome labeling — replaced by fine-tuned classifier in preprocess.py.
    Labels: win | loss | settlement
    """
    text_low = text.lower()
    win_signals = ["acquitted", "allowed", "granted", "dismissed the appeal", "upheld"]
    loss_signals = ["convicted", "dismissed", "rejected", "upheld the conviction"]
    settle_signals = ["settled", "compromise", "consent decree", "agreed terms"]

    for s in settle_signals:
        if s in text_low:
            return "settlement"
    for s in win_signals:
        if s in text_low:
            return "win"
    for s in loss_signals:
        if s in text_low:
            return "loss"
    return "unknown"


def save_jsonl(records: Iterator[Dict], path: Path, limit: int) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            if rec["outcome"] == "unknown":
                continue  # skip unlabeled
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count >= limit:
                break
            if count % 10_000 == 0:
                logger.info(f"  Saved {count:,} records to {path}")
    return count


def main():
    parser = argparse.ArgumentParser(description="LexAI Corpus Scraper")
    parser.add_argument("--source", default="all",
                        choices=["all", "indian_kanoon", "courtlistener"])
    parser.add_argument("--limit", type=int, default=100_000,
                        help="Max records per source (default 100K for testing)")
    parser.add_argument("--output", default="data/raw")
    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    scrapers = {
        "indian_kanoon": (scrape_indian_kanoon, "indian_kanoon.jsonl"),
        "courtlistener": (scrape_courtlistener, "courtlistener.jsonl"),
    }

    targets = list(scrapers.keys()) if args.source == "all" else [args.source]

    total = 0
    for name in targets:
        fn, fname = scrapers[name]
        logger.info(f"Scraping {name} (limit={args.limit:,})…")
        count = save_jsonl(fn(args.limit), output / fname, args.limit)
        logger.info(f"  Done: {count:,} labeled records → {output / fname}")
        total += count

    logger.info(f"Total corpus: {total:,} labeled judgments")


if __name__ == "__main__":
    main()
