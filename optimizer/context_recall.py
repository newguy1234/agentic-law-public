"""Context recall of retrieval set-ups, without any LLM: for each sample question, the share of the reference
answer's key facts (numbers, acronyms / capitalised terms, long rare words not already in the question) that
appear in the context the package would give the model. Compares parsing / chunking / context-fill variants.

    python optimizer/context_recall.py <corpus_pdf_dir> <sample_qa.json> [variant ...]
"""

import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "submission_v51"
sys.path.insert(0, str(PKG))
from agent_tools import format_hits  # noqa: E402
from paperdb import DEFAULT_DB_PATH, PaperDB, chunk_text  # noqa: E402

STOP = set("""about above after again against because before being below between both could during each
further having other should their there these those through under until which while would within without
however therefore although""".split())


def key_facts(question: str, answer: str) -> set[str]:
    q = question.lower()
    facts = set()
    for tok in re.findall(r"[A-Za-z0-9][\w\-./%]*[\w%]|\d", answer):
        t = tok.strip(".,;:").lower()
        if not t or t in q or t in STOP:
            continue
        if any(c.isdigit() for c in tok) or (len(tok) > 1 and (tok.isupper() or any(c.isupper() for c in tok[1:]))) \
                or len(tok) >= 9:
            facts.add(t)
    return facts


# ---- parsing / chunking variants --------------------------------------------------------------------
def pdf_text_plain(path: Path) -> str:
    import pymupdf
    with pymupdf.open(path) as doc:
        return "\n".join(page.get_text() for page in doc)


def pdf_paragraphs(path: Path) -> list[str]:
    """PyMuPDF blocks in reading order as paragraphs; running headers/footers (repeated on many pages) and
    bare page numbers dropped; hyphenated line breaks joined."""
    import pymupdf
    pages = []
    with pymupdf.open(path) as doc:
        for page in doc:
            blocks = [b[4] for b in page.get_text("blocks", sort=True) if b[6] == 0]
            pages.append([re.sub(r"\s+", " ", re.sub(r"-\n(?=[a-z])", "", b)).strip() for b in blocks])
    norm = lambda s: re.sub(r"\d+", "#", s.lower())
    counts = Counter(norm(b) for p in pages for b in set(p) if len(b) < 120)
    repeated = {k for k, n in counts.items() if len(pages) >= 4 and n >= 0.3 * len(pages)}
    out = []
    for p in pages:
        for b in p:
            if not b or re.fullmatch(r"[\d\s.|/-]+", b) or (len(b) < 120 and norm(b) in repeated):
                continue
            out.append(unicodedata.normalize("NFKC", b))
    return out


def pack_paragraphs(paras: list[str], size: int = 800, overlap: int = 150) -> list[str]:
    """Simple RAG's chunker: greedily pack paragraphs into ~size-char chunks, carrying a tail overlap."""
    chunks, cur = [], ""
    for p in paras:
        if cur and len(cur) + len(p) + 1 > size:
            chunks.append(cur)
            cur = cur[-overlap:] + " " + p
        else:
            cur = f"{cur} {p}".strip()
        while len(cur) > size * 2:  # one huge paragraph: cut on whitespace
            cut = cur.rfind(" ", size, size * 2) if cur.rfind(" ", size, size * 2) > 0 else size * 2
            chunks.append(cur[:cut]); cur = cur[cut - overlap:]
    if cur:
        chunks.append(cur)
    return chunks


def build_corpus(pdfs, model, mode: str) -> PaperDB:
    db = PaperDB(PKG / "__recall__.db", in_memory=True, device="cpu")
    db._model = model
    for p in pdfs:
        try:
            if mode == "window":  # current package: whitespace-collapsed text, 1000-char windows, 200 overlap
                chunks = chunk_text(pdf_text_plain(p))
            else:
                chunks = pack_paragraphs(pdf_paragraphs(p))
        except Exception as e:
            print("skip", p.name, e); continue
        if chunks:
            db.add_paper(f"corpus:{p.name}", p.name, p.stem,
                         [{"kind": "text", "position": i, "text": t} for i, t in enumerate(chunks)], topic="corpus")
    return db


def fill(hits, tokenizer, budget):
    out, used = [], 0
    for h in hits:
        n = len(tokenizer(h["text"], add_special_tokens=False)["input_ids"])
        if used + n > budget:
            break
        out.append(h); used += n
    return out, used


def dense_only(db: PaperDB, query: str, k: int):
    ids, kinds, papers, matrix = db._load_index()
    scores = matrix @ db.embed([query])[0]
    return [dict(db.get_chunk(int(ids[i])), score=float(scores[i])) for i in np.argsort(-scores)[:k]]


def main():
    pdf_dir, qfile = Path(sys.argv[1]), sys.argv[2]
    variants = sys.argv[3:] or ["current", "window_fill9k", "para_fill9k", "para_dense_fill9k", "para_fill6k"]
    qs = json.load(open(qfile, encoding="utf-8"))
    qs = qs if isinstance(qs, list) else next(v for v in qs.values() if isinstance(v, list))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    knowledge = PaperDB(DEFAULT_DB_PATH, in_memory=True, device="cpu")
    pdfs = sorted(pdf_dir.glob("*.pdf"))
    dbs = {}
    report = {}
    for v in variants:
        mode = "window" if v in ("current", "window_fill9k") else "para"
        if mode not in dbs:
            t = time.time()
            dbs[mode] = build_corpus(pdfs, knowledge.model, mode)
            print(f"[{mode}] indexed {dbs[mode].stats()['chunks']} chunks in {time.time() - t:.0f}s", flush=True)
        db = dbs[mode]
        rec, toks, dom = [], [], {}
        t = time.time()
        for q in qs:
            if v == "current":  # = main._build_context: 12 corpus (<=4/paper) + 4 arXiv (cos >= 0.30), cap 10k
                hits = db.search(q["question"], k=12, max_per_paper=4)
                hits += [h for h in knowledge.search(q["question"], k=4) if h["score"] >= 0.30]
                hits, used = fill(hits, tok, 10_000)
            else:  # name parts: dense | rerank | kb8 | fill<N>k
                budget = int(re.search(r"fill(\d+)k", v).group(1)) * 1000
                k = 100 if "rerank" in v else 60
                cand = dense_only(db, q["question"], 120) if "dense" in v else db.search(q["question"], k=k, max_per_paper=10)
                if "rerank" in v:
                    from reranker import rerank
                    cand = rerank(q["question"], cand, None, "cpu")
                if "kb8" in v:
                    cand = [h for h in knowledge.search(q["question"], k=8) if h["score"] >= 0.30] + cand
                hits, used = fill(cand, tok, budget)
            ctx = format_hits(hits, max_chars=10_000).lower()
            facts = key_facts(q["question"], q["answer"])
            r = sum(f in ctx for f in facts) / len(facts) if facts else 1.0
            rec.append(r); toks.append(used); dom.setdefault(q["domain"], []).append(r)
        report[v] = {"recall": float(np.mean(rec)), "per_domain": {d: float(np.mean(x)) for d, x in dom.items()},
                     "context_tokens": float(np.mean(toks)), "per_question": [round(x, 2) for x in rec],
                     "seconds_per_q": (time.time() - t) / len(qs)}
        print(f"{v:18s} recall {100 * report[v]['recall']:5.1f} | " + " ".join(f"{d} {100 * x:.0f}" for d, x in report[v]["per_domain"].items())
              + f" | {report[v]['context_tokens']:.0f} ctx tokens | {report[v]['seconds_per_q']:.2f}s/q", flush=True)
    json.dump(report, open(ROOT / "results" / "context_recall.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
