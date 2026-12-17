"""Does query expansion with a draft answer fix the "ranked too low" gap? (HyDE / query2doc idea)

For the same QASA questions as qasa_recall.py, a local LLM (Ollama) writes a short closed-book draft answer
(cached), then the submission's own retrieval is run with (a) the question and (b) question + draft, and the
gold-evidence hit rate / gap breakdown is compared. This is the second retrieval of the gated consolidation.

    python optimizer/qasa_hyde.py [n_questions] [ollama_model]
"""

import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qasa_recall as qr  # noqa: E402

CACHE = qr.ROOT / "results" / "qasa_drafts.json"


def draft(question: str, model: str) -> str:
    r = requests.post("http://localhost:11434/api/chat", timeout=600, json={
        "model": model, "stream": False, "options": {"temperature": 0, "num_predict": 90, "num_ctx": 1024},
        "messages": [{"role": "system", "content": "You are an AI/ML research expert. Answer briefly and technically "
                                                   "(2-3 sentences), naming the methods, metrics and terms involved."},
                     {"role": "user", "content": question}]}).json()
    return r.get("message", {}).get("content", "").strip()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200
    model = sys.argv[2] if len(sys.argv) > 2 else "olmo-3:7b-instruct"
    qs = qr.load(n)
    cache = json.load(open(CACHE, encoding="utf-8")) if CACHE.exists() else {}
    for i, x in enumerate(qs):
        key = f"{x['paper_id']}#{x['question_id']}"
        if key not in cache:
            cache[key] = draft(x["question"], model)
            json.dump(cache, open(CACHE, "w", encoding="utf-8"), indent=1)
        if i % 20 == 0:
            print(f"drafts {i + 1}/{len(qs)}", flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    base = qr.run("fill9k_window", qs, tok)
    key = lambda x: "%s#%s" % (x["paper_id"], x["question_id"])
    expanded = [dict(x, question=x["question"] + " " + cache[key(x)][:600]) for x in qs]
    exp = qr.run("fill9k_window", expanded, tok)
    for name, r in [("question only", base), ("question + draft answer", exp)]:
        print(f"{name:26s} gold-evidence hit {100 * r['hit']:5.1f} | coverage {100 * r['coverage']:5.1f} | "
              f"misses {r['misses']}: {r['gaps']} | by type {r['hit_by_type']}", flush=True)
    # union of both contexts = what the gated second retrieval adds when the first answer is doubted
    json.dump({"question_only": base, "question_plus_draft": exp}, open(qr.ROOT / "results" / "qasa_hyde.json", "w"), indent=1)
