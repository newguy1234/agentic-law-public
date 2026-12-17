"""Does the model's own P(True) predict which answers are wrong? (Kadavath et al. 2022, "Language Models
(Mostly) Know What They Know".) Reference-free self-check: the model sees the context, the question and its
own answer and is asked True/False; P(True) is read from the first-token probabilities (one output token).

Compares, on cached local answers with cached strict verdicts, how well each signal separates right from
wrong answers (AUROC: 0.5 = chance, 1.0 = perfect): P(True), the fuzzy gate reliability, and answer support.

    python optimizer/ptrue_gate.py <corpus_dir> <sample_qa.json> [variant=A] [ctx_tokens=3000]
"""

import json
import math
import os
import sys
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "submission_v51"))
MODEL = os.environ.get("LOCAL_MODEL", "olmo-3:7b-instruct")

SELF_CHECK = """Context:
{context}

Question: {question}

Proposed answer:
{answer}

Judge the proposed answer against the context. Is it correct, and does it answer the question that was actually
asked (not a related one), without contradicting the context? Reply with exactly one word: True or False."""


def p_true(question, context, answer):
    r = requests.post("http://localhost:11434/api/chat", timeout=3600, json={
        "model": MODEL, "stream": False, "logprobs": True, "top_logprobs": 10,
        "options": {"temperature": 0, "num_predict": 1, "num_ctx": 8192},
        "messages": [{"role": "user", "content": SELF_CHECK.format(context=context, question=question, answer=answer)}]}).json()
    top = {t["token"].strip().lower(): t["logprob"] for t in (r.get("logprobs") or [{}])[0].get("top_logprobs", [])}
    pt, pf = math.exp(top.get("true", -99)), math.exp(top.get("false", -99))
    return pt / (pt + pf) if pt + pf > 0 else 0.5


def auroc(scores, labels):
    """P(score of a right answer > score of a wrong answer); ties count half."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return float("nan")
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


if __name__ == "__main__":
    corpus, qfile = sys.argv[1], sys.argv[2]
    variant = sys.argv[3] if len(sys.argv) > 3 else "A"
    ctx_tokens = int(sys.argv[4]) if len(sys.argv) > 4 else 3000
    os.environ.update(E2E_JUDGE_MODE="strict", E2E_JUDGE_THRESHOLD="0.7",
                      E2E_JUDGE_CACHE=str(ROOT / "results" / "local_ab" / "judge_cache.json"))
    import ollama_shim
    ollama_shim.install(MODEL, num_ctx=12288)
    import main
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    main.DEVICE = "cpu"
    main.CONTEXT_FILL_TOKENS, main.CHUNK_MODE = 9000, ("window2" if variant == "W2" else "window")
    qs = json.load(open(qfile, encoding="utf-8"))
    ans = json.load(open(ROOT / "results" / "local_ab" / f"answers_{variant}.json", encoding="utf-8"))
    src = open(ROOT / "kaggle" / "e2e_judge.py", encoding="utf-8").read().split("\ndef calibrate")[0]
    sys.argv = ["j", qfile, str(ROOT / "results" / "local_ab"), MODEL]
    J = {"__name__": "j"}
    exec(src, J)
    cache = ROOT / "results" / f"ptrue_{variant}.json"
    done = json.load(open(cache, encoding="utf-8")) if cache.exists() else {}
    rows = []
    for q in qs:
        qid, a = str(q["id"]), ans.get(str(q["id"]), "")
        ctx = main._build_context(q["question"], corpus, tok)
        short = tok.decode(tok(ctx, add_special_tokens=False)["input_ids"][:ctx_tokens])  # top-ranked passages first
        if qid not in done:
            done[qid] = p_true(q["question"], short, a)
            json.dump(done, open(cache, "w", encoding="utf-8"), indent=1)
        ok = J["verdict"](q, a)[0]
        main.GATE_MODE = "fuzzy"
        g = main._gate(a, ctx, q["question"])
        rows.append({"id": qid, "ok": ok, "p_true": done[qid], "fuzzy": g["reliability"], "support": g["support"]})
        print(f"q{qid} ok={int(ok)} P(True)={done[qid]:.3f} fuzzy={g['reliability']} support={g['support']}", flush=True)
    labels = [r["ok"] for r in rows]
    for k in ["p_true", "fuzzy", "support"]:
        print(f"AUROC {k:8s} {auroc([r[k] for r in rows], labels):.3f}", flush=True)
    for cut in [0.5, 0.7, 0.9]:
        fl = [r for r in rows if r["p_true"] < cut]
        print(f"P(True) < {cut}: flags {len(fl)}, catches {sum(not r['ok'] for r in fl)}/{labels.count(False)} wrong", flush=True)
