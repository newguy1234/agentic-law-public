"""Re-index the shipped knowledge base at paragraph level, with per-paragraph tags and the winning models.

    .venv\\Scripts\\python.exe -m scraper.reindex

Reads results/retrieval_benchmark.json and applies its verdict:
  * embedder  - the best mean MRR@5 on real questions (MiniLM stays unless a candidate wins)
  * reranker  - kept / swapped / disabled for pre-retrieval and DEEP_SEARCH, per the measurements
  * tag boost - recorded in retrieval_config.json (used by the toolbox only if it won)
Then rebuilds submission/papers.db: every paper re-segmented into sentence-aligned paragraphs (section
headings respected), each paragraph tagged, embedded, int8-quantised and zlib-compressed; paper-level
tags and the term dictionary are carried over. The previous DB is kept in data/papers_before_reindex.db.
"""

import json
import shutil
import sqlite3
import sys
import time
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SUB = ROOT / "submission"
CANDIDATES = ROOT / "data" / "candidates"
BENCH = ROOT / "results" / "retrieval_benchmark.json"
EMBEDDERS = {"MiniLM-L6 (current)": None, "bge-small-en-v1.5": CANDIDATES / "bge-small-en-v1.5"}
PREFIXES = {"bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}
RERANKERS = {"ms-marco-MiniLM (current)": None, "mxbai-rerank-xsmall": CANDIDATES / "mxbai-rerank-xsmall-v1"}


def decide() -> dict:
    table = json.loads(BENCH.read_text(encoding="utf-8"))["mrr5"]
    mean = {k: v[-1] for k, v in table.items()}
    best_embedder = max(EMBEDDERS, key=lambda e: mean.get(f"{e} | hybrid -refs", -1))
    base = mean[f"{best_embedder} | hybrid -refs"]
    rerank_scores = {r: mean.get(f"{best_embedder} | hybrid -refs + {r}", -1) for r in RERANKERS}
    best_reranker = max(rerank_scores, key=rerank_scores.get)
    use_rerank = rerank_scores[best_reranker] > base
    boost = mean.get(f"{best_embedder} | hybrid -refs +qtype boost", -1) > base
    refs = mean[f"{best_embedder} | hybrid -refs"] >= mean.get(f"{best_embedder} | hybrid", -1)
    return {"embedder": best_embedder, "reranker": best_reranker if use_rerank else None, "qtype_boost": boost,
            "exclude_references": refs, "baseline_mrr": base, "rerank_mrr": rerank_scores, "table_mean": mean}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.path.insert(0, str(ROOT))
    from submission.agent_tools import _stitch
    from submission.paperdb import PaperDB
    from submission.segment import paragraphs_from_text, tag_paragraph
    from sentence_transformers import SentenceTransformer

    verdict = decide()
    print("benchmark verdict:", json.dumps({k: v for k, v in verdict.items() if k != "table_mean"}, indent=1))

    # models: swap in the winners (the old copies are kept under data/)
    if EMBEDDERS[verdict["embedder"]] is not None:
        shutil.move(str(SUB / "embed_model"), str(ROOT / "data" / "embed_model_before_reindex"))
        shutil.copytree(EMBEDDERS[verdict["embedder"]], SUB / "embed_model")
    (SUB / "embed_model" / "query_prefix.txt").write_text(PREFIXES.get(verdict["embedder"], ""), encoding="utf-8")
    if verdict["reranker"] and RERANKERS[verdict["reranker"]] is not None:
        shutil.move(str(SUB / "rerank_model"), str(ROOT / "data" / "rerank_model_before_reindex"))
        shutil.copytree(RERANKERS[verdict["reranker"]], SUB / "rerank_model")
    config = {"rerank_preretrieval": verdict["reranker"] is not None, "rerank_deep_search": verdict["reranker"] is not None,
              "qtype_boost": verdict["qtype_boost"], "exclude_references": verdict["exclude_references"],
              "source": "optimizer/retrieval_benchmark.py (real questions only)", "mrr5": verdict["table_mean"]}
    (SUB / "retrieval_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    # rebuild the DB
    old_path, new_path = SUB / "papers.db", SUB / "papers_reindexed.db"
    backup = ROOT / "data" / "papers_before_reindex.db"
    shutil.copy2(old_path, backup)
    if new_path.exists():
        new_path.unlink()
    old = sqlite3.connect(old_path)
    model = SentenceTransformer(str(SUB / "embed_model"))
    new = PaperDB(new_path)
    new._model = model
    papers = old.execute("SELECT id, source, url, title, authors, published, topic, abstract_z, tags FROM papers").fetchall()
    t0, n_paras = time.time(), 0
    for i, (pid, source, url, title, authors, published, topic, abstract_z, tags) in enumerate(papers, 1):
        rows = old.execute("SELECT position, text_z FROM chunks WHERE paper_id = ? AND kind = 'text' ORDER BY position",
                           (pid,)).fetchall()
        abstract = [zlib.decompress(z).decode("utf-8") for pos, z in rows if pos < 0]
        body = _stitch([zlib.decompress(z).decode("utf-8") for pos, z in rows if pos >= 0])
        paras = [("abstract", a) for a in abstract] + paragraphs_from_text(body)
        chunks = [{"kind": "text", "position": n - len(abstract), "text": p, "ctags": tag_paragraph(p, sec)}
                  for n, (sec, p) in enumerate(paras)]
        if not chunks:
            continue
        new_id = new.add_paper(source, url, title, chunks, authors=authors, published=published, topic=topic,
                               abstract=zlib.decompress(abstract_z).decode("utf-8") if abstract_z else None)
        new.conn.execute("UPDATE papers SET tags = ? WHERE id = ?", (tags, new_id))
        n_paras += len(chunks)
        if i % 100 == 0:
            new.conn.commit()
            rate = n_paras / (time.time() - t0)
            print(f"  [{i}/{len(papers)}] {n_paras} paragraphs, {rate:.0f}/s, eta {(len(papers) - i) * (time.time() - t0) / i / 60:.0f} min",
                  flush=True)
    new.conn.commit()
    # carry over the term dictionary (paper ids are remapped through the source key)
    remap = {src: nid for nid, src in new.conn.execute("SELECT id, source FROM papers")}
    old_src = dict(old.execute("SELECT id, source FROM papers").fetchall())
    from submission.terms import SCHEMA as TERMS_SCHEMA
    new.conn.executescript(TERMS_SCHEMA)
    rows = [(t, s, r, tg, remap[old_src[p]], c) for t, s, r, tg, p, c in
            old.execute("SELECT term, surface, relation, target, paper_id, count FROM terms") if old_src.get(p) in remap]
    new.conn.executemany("INSERT OR REPLACE INTO terms VALUES (?, ?, ?, ?, ?, ?)", rows)
    new.conn.commit()
    new.vacuum()
    stats = new.stats()
    old.close()
    new.conn.close()
    shutil.move(str(new_path), str(old_path))
    print(f"\nre-indexed: {stats} ({len(rows)} term relations carried over) in {(time.time() - t0) / 60:.0f} min")


if __name__ == "__main__":
    main()
