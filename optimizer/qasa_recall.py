"""QASA evidence recall of the submission's retrieval, without any LLM.

QASA (LG AI Research, ICML 2023, MIT licence): researcher-written questions about 112 AI/ML papers, each
with the gold evidence paragraphs its answer is composed from. The 112 papers are the corpus_dir; for each
question the package's own main._build_context() builds the context exactly as in the submission, and we
measure whether the gold paragraphs made it in (6-word shingle overlap >= 50% counts as found).

    python optimizer/qasa_recall.py [n_questions] [variant ...]
    variants: fill<N>k_window | fill<N>k_para | kb<K>_... (knowledge-base passages first) | default
"""

import json
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
QASA = ROOT / "data" / "benchmarks" / "qasa"
PACKAGE = os.environ.get("QASA_SUBMISSION", "submission_v51")
sys.path.insert(0, str(ROOT / PACKAGE))
import main  # noqa: E402  (the submission package itself)

main.DEVICE = "cpu"
import paperdb as _pdb  # noqa: E402
if os.environ.get("QASA_EMBED"):  # another embedding model for the corpus index (e.g. a cached BGE snapshot)
    _pdb.EMBEDDING_MODEL = os.environ["QASA_EMBED"]
    _pdb.QUERY_PREFIX = os.environ.get("QASA_QUERY_PREFIX", "")


def shingles(text: str, n: int = 6) -> set:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(toks[i:i + n]) for i in range(max(0, len(toks) - n + 1))}


def load(n: int, seed: int = 0):
    data = list(json.load(open(QASA / "testset_answerable_1554_v1.1.json", encoding="utf-8")).values())
    have = {p.stem for p in (QASA / "pdfs").glob("*.pdf")}
    qs = [x for x in data if x.get("arxiv_id") and x["arxiv_id"].strip().replace("/", "_") in have
          and any(len(e.get("context", "").split()) >= 15 for e in x["evidential_info"])]
    random.Random(seed).shuffle(qs)
    per_paper, out = {}, []
    for x in qs:  # at most 4 questions per paper so a few papers do not dominate
        if per_paper.get(x["paper_id"], 0) < 4:
            per_paper[x["paper_id"]] = per_paper.get(x["paper_id"], 0) + 1
            out.append(x)
        if len(out) == n:
            break
    return out


def run(variant: str, qs, tok):
    import paperdb
    m_rrf = re.search(r"@rrf(\d+)", variant); m_bw = re.search(r"@bw([\d.]+)", variant)
    paperdb.RRF_K = int(m_rrf.group(1)) if m_rrf else 60
    paperdb.BM25_WEIGHT = float(m_bw.group(1)) if m_bw else 1.0
    m_rr = re.search(r"@rr(\d+)", variant)
    main.FILL_RERANK = int(m_rr.group(1)) if m_rr else 0
    variant = re.sub(r"@rrf\d+|@bw[\d.]+|@rr\d+", "", variant)
    cut = float(variant.split("@cut")[1]) if "@cut" in variant else 0.0
    variant = variant.split("@cut")[0]
    main.FILL_MIN_REL = cut
    main.TERM_GATE = variant.startswith("g_")
    variant = variant[2:] if main.TERM_GATE else variant
    title = variant.startswith("t_")
    variant = variant[2:] if title else variant
    m = re.match(r"(?:kb(\d+)_)?(?:fill(\d+)k_(window2|window|para)|default)$", variant)
    assert m, f"bad variant {variant}"
    kb, fill, chunk = int(m.group(1) or 0), int(m.group(2) or 0) * 1000, m.group(3) or "window"
    if getattr(main, "CHUNK_MODE", chunk) != chunk or getattr(main, "CHUNK_TITLE", title) != title:
        # re-index for packages exposing a selectable chunking mode
        for k in [k for k in main._cache if isinstance(k, tuple)]:
            main._cache.pop(k)
    main.CHUNK_MODE, main.CONTEXT_FILL_TOKENS, main.FILL_KB_K, main.CHUNK_TITLE = chunk, fill, kb, title
    # The active submission exposes its fill budget separately from the older LEAN package's
    # CONTEXT_FILL_TOKENS. Keep this benchmark variant meaningful for either package.
    if hasattr(main, "RETRIEVAL_CONTEXT_TOKENS"):
        main.RETRIEVAL_CONTEXT_TOKENS = fill or main.RETRIEVAL_CONTEXT_TOKENS
    corpus_dir = str(QASA / "pdfs")
    hit, cover, toks, t0 = [], [], [], time.time()
    main._build_context(qs[0]["question"], corpus_dir, tok)  # make sure the corpus is indexed
    corpus = main._cache[("retrievers", corpus_dir)][0]
    from paperdb import _unz
    chunk_sh, chunk_src = {}, {}
    for cid, src, tz in corpus.conn.execute("SELECT c.id, p.source, c.text_z FROM chunks c JOIN papers p ON p.id = c.paper_id"):
        chunk_sh[cid], chunk_src[cid] = shingles(_unz(tz)), src
    gaps, per_type = {}, {}
    for x in qs:
        ctx = main._build_context(x["question"], corpus_dir, tok)
        have = shingles(ctx)
        gold = [shingles(e["context"]) for e in x["evidential_info"] if len(e.get("context", "").split()) >= 15]
        found = [len(g & have) / len(g) >= 0.5 for g in gold if g]
        hit.append(any(found)); cover.append(sum(found) / len(found) if found else 0.0)
        toks.append(len(tok(ctx, add_special_tokens=False)["input_ids"]))
        qtype = re.sub(r"[^a-z]", "", x.get("question_type", "").lower().split("/")[0])[:7] or "other"
        per_type.setdefault(qtype, []).append(any(found))
        if any(found):
            continue
        # ---- gap diagnosis for a miss ----
        src = f"corpus:{x['arxiv_id'].strip().replace('/', '_')}.pdf"
        mine = [c for c, s in chunk_src.items() if s == src]
        union = set().union(*(chunk_sh[c] for c in mine)) if mine else set()
        g = max(gold, key=len)
        if not mine or len(g & union) / len(g) < 0.5:
            reason = "parse"            # gold paragraph is not in our extracted/indexed text at all
        else:
            best = max(mine, key=lambda c: len(g & chunk_sh[c]))
            ranked = [h["id"] for h in corpus.search(x["question"], k=600, max_per_paper=10_000)]
            rank = ranked.index(best) + 1 if best in ranked else 10_000
            paper_in_ctx = any(len(chunk_sh[c] & have) / max(1, len(chunk_sh[c])) >= 0.5 for c in mine)
            if not paper_in_ctx:
                reason = "paper_not_found" if rank > 60 else "cut_by_budget"
            else:
                reason = "ranked_too_low" if rank > 60 else "cut_by_budget"
        gaps[reason] = gaps.get(reason, 0) + 1
    return {"hit": float(np.mean(hit)), "coverage": float(np.mean(cover)), "ctx_tokens": float(np.mean(toks)),
            "s_per_q": (time.time() - t0) / len(qs), "misses": len(qs) - int(sum(hit)), "gaps": gaps,
            "hit_by_type": {k: round(float(np.mean(v)), 3) for k, v in per_type.items()}}


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 200
    variants = [v for v in sys.argv[1:] if not v.isdigit()] or ["default", "fill9k_window", "kb6_fill9k_window",
                                                                "fill12k_window", "fill9k_para"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    qs = load(n)
    print(f"{len(qs)} QASA questions over {len({x['paper_id'] for x in qs})} papers", flush=True)
    report = {}
    for v in variants:
        report[v] = r = run(v, qs, tok)
        print(f"{v:22s} gold-evidence hit {100 * r['hit']:5.1f} | coverage {100 * r['coverage']:5.1f} | "
              f"{r['ctx_tokens']:.0f} ctx tokens | {r['s_per_q']:.2f}s/q", flush=True)
        print(f"{'':22s} misses {r['misses']}: {r['gaps']} | hit by question type {r['hit_by_type']}", flush=True)
    json.dump(report, open(ROOT / "results" / os.environ.get("QASA_OUT", "qasa_recall.json"), "w", encoding="utf-8"), indent=1)
