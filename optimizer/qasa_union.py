"""Gold-evidence hit for the union of two retrievals (question; question + draft answer), as the gated
consolidation sees both: first context (60% of its budget) + second retrieval (40%)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qasa_recall as qr
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
qs = qr.load(200)
drafts = json.load(open(qr.ROOT / "results" / "qasa_drafts.json", encoding="utf-8"))
main = qr.main
main.CHUNK_MODE, main.CONTEXT_FILL_TOKENS, main.FILL_KB_K = "window", 9000, 0
d = str(qr.QASA / "pdfs")
res = {"first": [], "second6k": [], "union_merged": [], "union_full": []}
for x in qs:
    gold = [qr.shingles(e["context"]) for e in x["evidential_info"] if len(e.get("context", "").split()) >= 15]
    hitf = lambda ctx: any(len(g & qr.shingles(ctx)) / len(g) >= 0.5 for g in gold if g)
    c1 = main._build_context(x["question"], d, tok)
    c2 = main._build_context(x["question"] + " " + drafts["%s#%s" % (x["paper_id"], x["question_id"])][:600], d, tok, fill_tokens=6000)
    res["first"].append(hitf(c1)); res["second6k"].append(hitf(c2))
    res["union_merged"].append(hitf(main._merge_contexts(c1, c2, 16000)))  # what the consolidation call now sees
    res["union_full"].append(hitf(c1) or hitf(c2))
for k, v in res.items():
    print(f"{k:14s} gold-evidence hit {100 * sum(v) / len(v):.1f}", flush=True)
