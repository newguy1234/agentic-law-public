"""QASA gold-evidence recall for the literature-derived retrieval switches, one at a time and combined.

    QASA_SUBMISSION=submission python optimizer/atlas_ablation_recall.py [n_questions]

Retrieval-only proxy: it shows whether the context gains the annotated evidence, not answer accuracy.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("QASA_SUBMISSION", "submission")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import qasa_recall as qr  # noqa: E402

main = qr.main
CONFIGS = {
    "base": {},
    "multi_intent": {"MULTI_INTENT": True},
    "neighbor1": {"NEIGHBOR_DEPTH": 1},
    "rerank_fusion": {"RERANK_FUSION": True},
    "table_probe8": {"TABLE_PROBE_K": 8},
    "all": {"MULTI_INTENT": True, "NEIGHBOR_DEPTH": 1, "RERANK_FUSION": True, "TABLE_PROBE_K": 8},
}
DEFAULTS = {"MULTI_INTENT": False, "NEIGHBOR_DEPTH": 0, "RERANK_FUSION": False, "TABLE_PROBE_K": 0}

if __name__ == "__main__":
    from transformers import AutoTokenizer

    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100
    only = sys.argv[2:] or list(CONFIGS)
    tok = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    qs = qr.load(n)
    print(f"{len(qs)} QASA questions over {len({x['paper_id'] for x in qs})} papers", flush=True)
    out_path = qr.ROOT / "results" / "atlas_method_improve_20261012" / "ablation_recall.json"
    report = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    for name in only:
        for key, value in {**DEFAULTS, **CONFIGS[name]}.items():
            setattr(main, key, value)
        report[name] = r = qr.run("default", qs, tok)
        print(f"{name:16s} hit {100 * r['hit']:5.1f} | coverage {100 * r['coverage']:5.1f} | "
              f"{r['ctx_tokens']:.0f} ctx tokens | {r['s_per_q']:.2f}s/q | misses {r['gaps']}", flush=True)
        out_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
