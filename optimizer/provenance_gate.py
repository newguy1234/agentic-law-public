"""Evidence-provenance signals: WHICH passage does an answer's content come from, and is that passage one the
reranker judges relevant to the QUESTION? No LLM call.

Hypothesis (from our gate failure + Jin et al. ICLR 2025 + "First Drop of Ink" ICML 2026): wrong answers are not
unsupported, they are supported by the WRONG passage - a hard negative that shares vocabulary with the question.
Then the answer's term support is high (what we saw) but its provenance points at passages the question-aware
reranker ranks low. Correct answers draw on the passages that are most relevant to the question.

    python optimizer/provenance_gate.py <corpus_dir> <sample_qa.json> [variant=A]
"""

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "submission_v51"))
from ptrue_gate import auroc  # noqa: E402


def provenance(question, context, answer, main, rerank_texts):
    parts = [p for p in re.split(r"\n\n(?=\[)", context) if p.strip()]
    keys = [k for k in main._key_terms(answer) if k not in main._key_terms(question)]  # answer-specific content
    if not parts or not keys:
        return None
    rel = np.array(rerank_texts(question, parts, "cpu"), dtype=float)
    rank = np.argsort(np.argsort(-rel)) / max(1, len(parts) - 1)  # 0 = most question-relevant passage
    low = [p.lower() for p in parts]
    hits = np.array([[k in lp for lp in low] for k in keys], dtype=float)  # key term x passage
    found = hits.sum(1) > 0
    w = hits[found] / hits[found].sum(1, keepdims=True)  # each found term split over the passages containing it
    attr = w.sum(0) / max(1, found.sum())  # attribution share per passage
    top = int(np.argmax(attr))
    nums = [k for k in keys if any(c.isdigit() for c in k)]
    return {
        "support": float(found.mean()),
        "prov_rank": float((attr * rank).sum()),            # attribution-weighted relevance rank (low = good)
        "top_src_rank": float(rank[top]),                   # rank of the passage the answer leans on most
        "rel_gap": float(rel.max() - (attr * rel).sum()),   # how far below the best passage the answer's sources sit
        "unsupported_nums": float(sum(not any(n in lp for lp in low) for n in nums) / len(nums)) if nums else 0.0,
    }


if __name__ == "__main__":
    corpus, qfile = sys.argv[1], sys.argv[2]
    variant = sys.argv[3] if len(sys.argv) > 3 else "A"
    os.environ.update(E2E_JUDGE_MODE="strict", E2E_JUDGE_THRESHOLD="0.7",
                      E2E_JUDGE_CACHE=str(ROOT / "results" / "local_ab" / "judge_cache.json"))
    import main
    from reranker import rerank_texts
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    main.DEVICE = "cpu"
    main.CONTEXT_FILL_TOKENS, main.CHUNK_MODE = 9000, ("window2" if variant == "W2" else "window")
    qs = json.load(open(qfile, encoding="utf-8"))
    ans = json.load(open(ROOT / "results" / "local_ab" / f"answers_{variant}.json", encoding="utf-8"))
    src = open(ROOT / "kaggle" / "e2e_judge.py", encoding="utf-8").read().split("\ndef calibrate")[0]
    sys.argv = ["j", qfile, str(ROOT / "results" / "local_ab"), "olmo-3:7b-instruct"]
    J = {"__name__": "j"}
    exec(src, J)
    pt = json.load(open(ROOT / "results" / f"ptrue_{variant}.json", encoding="utf-8"))
    rows = []
    for q in qs:
        qid = str(q["id"])
        ctx = main._build_context(q["question"], corpus, tok)
        f = provenance(q["question"], ctx, ans.get(qid, ""), main, rerank_texts)
        if f is None:
            continue
        f.update(id=qid, ok=J["verdict"](q, ans.get(qid, ""))[0], p_true=pt.get(qid, 0.5))
        rows.append(f)
        print(f"q{qid} ok={int(f['ok'])} " + " ".join(f"{k}={f[k]:.2f}" for k in
              ["support", "prov_rank", "top_src_rank", "rel_gap", "unsupported_nums", "p_true"]), flush=True)
    lab = [r["ok"] for r in rows]
    print(f"{len(rows)} answers, {lab.count(False)} wrong", flush=True)
    for k, sign in [("support", 1), ("prov_rank", -1), ("top_src_rank", -1), ("rel_gap", -1),
                    ("unsupported_nums", -1), ("p_true", 1)]:
        print(f"AUROC {k:16s} {auroc([sign * r[k] for r in rows], lab):.3f}", flush=True)  # oriented: high = correct
    json.dump(rows, open(ROOT / "results" / f"provenance_{variant}.json", "w", encoding="utf-8"), indent=1)
