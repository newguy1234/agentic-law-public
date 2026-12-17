"""Which embedder / reranker / tag boost should ship? Measured on real-question sources only.

    .venv\\Scripts\\python.exe -m optimizer.retrieval_benchmark

Builds a paragraph-level test collection (gold papers of the style-matched synthetic questions and of
QASPER test questions, plus random distractor papers), re-segmented and tagged exactly like the new
index, embeds it with each candidate embedder, and reports hit@5 / MRR@5 per question source for:
hybrid retrieval, + each reranker, + question-type tag boost. The challenge samples are not used.
"""

import json
import random
import re
import sys
import time
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from submission.agent_tools import _stitch
from submission.paperdb import PaperDB, DEFAULT_DB_PATH
from submission.segment import paragraphs_from_text, tag_paragraph

ROOT = Path(__file__).resolve().parent.parent
CANDIDATES = ROOT / "data" / "candidates"
EMBEDDERS = {
    "MiniLM-L6 (current)": ("sentence-transformers/all-MiniLM-L6-v2", ""),
    "bge-small-en-v1.5": (str(CANDIDATES / "bge-small-en-v1.5"), "Represent this sentence for searching relevant passages: "),
}
RERANKERS = {
    "ms-marco-MiniLM (current)": str(ROOT / "submission" / "rerank_model"),
    "mxbai-rerank-xsmall": str(CANDIDATES / "mxbai-rerank-xsmall-v1"),
}
QTYPE_RULES = [("comparative", r"\b(compare|compared|comparing|comparison|differ|difference|differences|versus|vs\.?|contrast|rather than|whereas)\b"),
               ("procedural", r"\b(calculate|compute|estimate|how many|how much|what would be the|round(ed|ing)?|derive|formula|equation|ratio|rate of|volume|decay constant|define it mathematically)\b"),
               ("causal", r"\b(why|how (do|does|did|is|are|can)|reason|cause[sd]?|purpose|role of|explain|mechanism|lead to|result in)\b"),
               ("predictive", r"\b(if|would|predict|expected|what happens|appropriate|suppose|in the case|could)\b")]


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", unicodedata.normalize("NFKC", text).lower())


def qtype(question: str) -> str:
    for t, p in QTYPE_RULES:
        if re.search(p, question.lower()):
            return t
    return "factual"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    random.seed(0)
    src = PaperDB(DEFAULT_DB_PATH)

    # ---- questions ---------------------------------------------------------------------------------
    questions = []
    for path in (ROOT / "data" / "qa").glob("synthetic-v2-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            chunk = src.get_chunk(int(item["chunk_id"]))
            if chunk:
                t = chunk["text"]
                snippet = norm(t[len(t) // 3: len(t) // 3 + 160])
                questions.append({"q": item["question"], "source": path.stem.replace("synthetic-v2-", "syn-"),
                                  "paper": chunk["paper_id"], "snippets": [snippet]})
    paper_ids = {q["paper"] for q in questions}
    all_ids = [r[0] for r in src.conn.execute("SELECT id FROM papers")]
    paper_ids |= set(random.sample(all_ids, 300))

    # ---- paragraph-level test collection (same segmentation + tags as the new index) -----------------
    paras = []  # (paper key, title, section, text, tags)
    for pid in sorted(paper_ids):
        title = src.conn.execute("SELECT title FROM papers WHERE id = ?", (pid,)).fetchone()[0]
        rows = src.conn.execute("SELECT text_z FROM chunks WHERE paper_id = ? AND kind = 'text' AND position >= 0 "
                                "ORDER BY position", (pid,)).fetchall()
        for section, p in paragraphs_from_text(_stitch([zlib.decompress(r[0]).decode("utf-8") for r in rows])):
            paras.append((f"p{pid}", title, section, p, tag_paragraph(p, section)))
    # QASPER test papers with annotated evidence
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("allenai/qasper", "qasper/test/0000.parquet", repo_type="dataset",
                                         revision="refs/convert/parquet")).sample(frac=1, random_state=0).head(40)
    for _, row in df.iterrows():
        key = f"q{row['id']}"
        sections = row["full_text"]
        text = " ".join(f"{n}. " + " ".join(ps) for n, ps in zip(sections["section_name"], sections["paragraphs"]))
        for section, p in paragraphs_from_text(text):
            paras.append((key, row["title"], section, p, tag_paragraph(p, section)))
        for question, answers in zip(row["qas"]["question"], row["qas"]["answers"]):
            ev = [e for a in answers["answer"] for e in a["evidence"] if len(e) > 80 and "FLOAT" not in e]
            if ev:
                questions.append({"q": f'In the paper "{row["title"]}": {question}', "source": "qasper", "paper": key,
                                  "snippets": [norm(e)[20:140] for e in ev[:3]]})
    para_norm = [norm(p[3]) for p in paras]
    for q in questions:
        q["gold"] = {i for i, t in enumerate(para_norm) if any(s and s in t for s in q["snippets"])}
        if isinstance(q["paper"], int):
            q["paper"] = f"p{q['paper']}"
    questions = [q for q in questions if q["gold"]]
    by_source = ", ".join(f"{s}: {sum(q['source'] == s for q in questions)}" for s in sorted({q["source"] for q in questions}))
    print(f"collection: {len(paras)} paragraphs from {len({p[0] for p in paras})} papers; "
          f"{len(questions)} questions with located gold paragraphs ({by_source})")

    # ---- shared keyword index + tag masks -------------------------------------------------------
    from submission.paperdb import SparseBM25, _tokens
    bm25 = SparseBM25(_tokens(p[3]) for p in paras)
    tag_rows = defaultdict(list)
    for i, p in enumerate(paras):
        for t in p[4]:
            tag_rows[t].append(i)
    excluded = np.zeros(len(paras), dtype=bool)
    for t in ("section:references", "section:acknowledgments"):
        excluded[tag_rows.get(t, [])] = True

    from sentence_transformers import CrossEncoder, SentenceTransformer
    rerankers = {name: CrossEncoder(path) for name, path in RERANKERS.items()}

    def rr(ranked, gold):
        return next((1 / r for r, i in enumerate(ranked[:5], 1) if i in gold), 0.0)

    results = defaultdict(lambda: defaultdict(list))  # config -> source -> [rr]
    for emb_name, (path, prefix) in EMBEDDERS.items():
        model = SentenceTransformer(path)
        t0 = time.time()
        vecs = model.encode([p[3] for p in paras], normalize_embeddings=True, batch_size=64, show_progress_bar=False)
        print(f"{emb_name}: embedded {len(paras)} paragraphs in {time.time() - t0:.0f}s")
        qvecs = model.encode([prefix + q["q"] for q in questions], normalize_embeddings=True, show_progress_bar=False)
        for q, qv in zip(questions, qvecs):
            dense = vecs @ qv
            fused = np.zeros(len(paras))
            fused[np.argsort(-dense)] += 1 / (60 + np.arange(1, len(paras) + 1))
            fused[np.argsort(-bm25.get_scores(_tokens(q["q"])))] += 1 / (60 + np.arange(1, len(paras) + 1))
            for excl in (False, True):
                s = np.where(excluded, -np.inf, fused) if excl else fused
                ranked = list(np.argsort(-s)[:5])
                results[f"{emb_name} | hybrid{' -refs' if excl else ''}"][q["source"]].append(rr(ranked, q["gold"]))
            s = np.where(excluded, -np.inf, fused)
            boost = np.zeros(len(paras))
            boost[tag_rows.get(f"q:{qtype(q['q'])}", [])] = 0.004
            ranked = list(np.argsort(-(s + boost))[:5])
            results[f"{emb_name} | hybrid -refs +qtype boost"][q["source"]].append(rr(ranked, q["gold"]))
            cands = list(np.argsort(-s)[:20])
            for rname, rmodel in rerankers.items():
                scores = rmodel.predict([(q["q"], paras[i][3][:1500]) for i in cands], show_progress_bar=False)
                ranked = [cands[i] for i in np.argsort(-np.asarray(scores))]
                results[f"{emb_name} | hybrid -refs + {rname}"][q["source"]].append(rr(ranked, q["gold"]))

    sources = sorted({q["source"] for q in questions})
    print(f"\nMRR@5 (higher is better)   {'  '.join(f'{s:>9s}' for s in sources)}    MEAN")
    table = {}
    for config, per in results.items():
        vals = [float(np.mean(per[s])) for s in sources]
        table[config] = vals + [float(np.mean(vals))]
    for config, vals in sorted(table.items(), key=lambda kv: -kv[1][-1]):
        print(f"{config:60s} " + "  ".join(f"{v:9.3f}" for v in vals))
    (ROOT / "results" / "retrieval_benchmark.json").write_text(json.dumps({"sources": sources, "mrr5": table}, indent=2))


if __name__ == "__main__":
    main()
