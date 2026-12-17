"""Cross-encoder reranking of retrieved passages (bundled offline in rerank_model/).

Hybrid retrieval followed by a cross-encoder reranker is the strongest standard RAG pipeline in
recent benchmarks; whether it helps on *this* corpus is measured by optimizer/train_search_rl.py,
which records the decision in retrieval_config.json.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RERANK_MODEL_DIR = HERE / "rerank_model"
CONFIG_PATH = HERE / "retrieval_config.json"

_model = None


def load_config() -> dict:
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def available() -> bool:
    return RERANK_MODEL_DIR.exists()


def rerank_texts(query: str, texts: list[str], device: str | None = None):
    """Cross-encoder relevance score for each text (higher = more relevant)."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(str(RERANK_MODEL_DIR), device=device)
    return _model.predict([(query, t[:1500]) for t in texts], batch_size=32, show_progress_bar=False)


def rerank(query: str, hits: list[dict], top_n: int | None = None, device: str | None = None) -> list[dict]:
    """Reorder hits (dicts with "text") by cross-encoder score."""
    if not hits or not available():
        return hits[:top_n] if top_n else hits
    scores = rerank_texts(query, [f"{h.get('title', '')}. {h['text']}" for h in hits], device)
    for h, s in zip(hits, scores):
        h["rerank_score"] = float(s)
    ranked = sorted(hits, key=lambda h: h["rerank_score"], reverse=True)
    return ranked[:top_n] if top_n else ranked
