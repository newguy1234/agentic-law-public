"""Paper anchoring check on the sample questions (no LLM): which paper each question is anchored to, and the
reference answers' key-fact recall in the context per domain, with and without the soft paper anchor.

    python optimizer/anchor_eval.py <corpus_dir> <sample_qa.json> [anchor_share ...]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "optimizer"))
sys.path.insert(0, str(ROOT / "submission_v51"))
import main  # noqa: E402
from context_recall import key_facts  # noqa: E402

corpus_dir, qfile = sys.argv[1], sys.argv[2]
shares = [float(x) for x in sys.argv[3:]] or [0.0, 0.4]
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
main.DEVICE = "cpu"
main.LEAN, main.FILL_KB_K, main.CHUNK_MODE, main.CHUNK_TITLE = True, 0, "window2", True
main.CONTEXT_FILL_TOKENS, main.FILL_RERANK = 9000, 60
qs = json.load(open(qfile, encoding="utf-8"))
main._build_context(qs[0]["question"], corpus_dir, tok)
corpus = main._cache[("retrievers", corpus_dir)][0]
titles = dict(corpus.conn.execute("SELECT id, title FROM papers"))
for q in qs:
    pid = main._anchor_paper(q["question"], corpus)
    print(f"q{q['id']:>2} {q['domain'][:4]} anchor -> {(titles.get(pid) or '-')[:70]!s:72s} | {q['question'][:60]}", flush=True)
for share in shares:
    main.PAPER_ANCHOR = share
    dom = {}
    for q in qs:
        facts = key_facts(q["question"], q["answer"])
        ctx = main._build_context(q["question"], corpus_dir, tok).lower()
        rec = sum(f in ctx for f in facts) / len(facts) if facts else 1.0
        dom.setdefault(q["domain"], []).append(rec)
    print(f"anchor share {share}: key-fact recall " + " | ".join(f"{d} {100 * sum(v) / len(v):.1f}" for d, v in dom.items())
          + f" | domain-balanced {100 * sum(sum(v) / len(v) for v in dom.values()) / len(dom):.1f}", flush=True)
