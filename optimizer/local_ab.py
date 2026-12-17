"""Local end-to-end A/B of package variants when Kaggle is unavailable (OLMo-3 7B on Ollama, CPU).

Runs the submission's own retrieval + _lean_once over the 25 sample questions for each variant, caches every
answer as it is produced (resumable), then judges all variants with the fast (score) and strict judges and
prints accuracy, flips vs the first variant, accuracy by question type and questions every variant misses.

    python optimizer/local_ab.py <corpus_dir> <sample_qa.json> [variant ...]
    variant syntax: name=KEY:VALUE,KEY:VALUE  e.g. A=  D=CONTEXT_ORDER:edges  W2=CHUNK_MODE:window2
"""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "local_ab"
OUT.mkdir(parents=True, exist_ok=True)
MODEL = os.environ.get("LOCAL_MODEL", "olmo-3:7b-instruct")

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ollama_shim  # noqa: E402

ollama_shim.install(MODEL, num_ctx=12288)
sys.path.insert(0, str(ROOT / "submission_v51"))
import main  # noqa: E402

main.DEVICE = os.environ.get("AB_DEVICE", "cpu")  # Colab: AB_DEVICE=cuda (embeddings + reranker on the GPU)
BASE = dict(LEAN=True, CONTEXT_FILL_TOKENS=9000, CHUNK_MODE="window", FILL_KB_K=0, CONTEXT_ORDER="rank",
            FILL_MIN_REL=0.0, CONSOLIDATE=False, CHUNK_TITLE=False, FILL_RERANK=0, QUOTE_FIRST=False)


def parse_variant(spec: str):
    name, _, body = spec.partition("=")
    cfg = dict(BASE)
    for kv in filter(None, body.split(",")):
        k, v = kv.split(":", 1)
        cfg[k] = type(BASE[k])(v) if not isinstance(BASE[k], bool) else v.lower() == "true"
    return name, cfg


def main_():
    corpus, qfile = sys.argv[1], sys.argv[2]
    variants = [parse_variant(s) for s in (sys.argv[3:] or ["A=", "D=CONTEXT_ORDER:edges"])]
    qs = json.load(open(qfile, encoding="utf-8"))
    qs = qs if isinstance(qs, list) else next(v for v in qs.values() if isinstance(v, list))
    tok, model = main._load("allenai/Olmo-3-7B-Instruct")
    answers = {}
    for name, cfg in variants:
        path = OUT / f"answers_{name}.json"
        done = json.load(open(path, encoding="utf-8")) if path.exists() else {}
        prev_chunk = (main.CHUNK_MODE, main.CHUNK_TITLE)
        for k, v in cfg.items():
            setattr(main, k, v)
        if (cfg["CHUNK_MODE"], cfg["CHUNK_TITLE"]) != prev_chunk:
            for k in [k for k in main._cache if isinstance(k, tuple)]:
                main._cache.pop(k)
        for i, q in enumerate(qs):
            if str(q["id"]) in done:
                continue
            t = time.time()
            ctx = main._build_context(q["question"], corpus, tok)
            done[str(q["id"])] = main._lean_gated(q["question"], ctx, corpus, tok, model, 0.0)["final"]
            json.dump(done, open(path, "w", encoding="utf-8"), indent=1)
            print(f"[{name}] {i + 1}/{len(qs)} {time.time() - t:.0f}s {len(done[str(q['id'])].split())} words"
                  + (f" quote {main.QUOTE_STATS}" if cfg["QUOTE_FIRST"] else ""), flush=True)
        answers[name] = done
    # ---- judge ----
    src = open(ROOT / "kaggle" / "e2e_judge.py", encoding="utf-8").read().split("\ndef calibrate")[0]
    qby = {str(q["id"]): q for q in qs}
    for mode, thr in [("score", "0.85"), ("strict", "0.7")]:  # 0.85: cut-off calibrated for the 7B judge
        os.environ.update(E2E_JUDGE_MODE=mode, E2E_JUDGE_THRESHOLD=thr, E2E_JUDGE_CACHE=str(OUT / "judge_cache.json"))
        ns = {"__name__": "j"}; sys.argv = ["j", qfile, str(OUT), MODEL]; exec(src, ns)
        res = {}
        for name, _ in variants:
            v = ns["judge_many"]([(qby[k], a) for k, a in answers[name].items()])
            res[name] = dict(zip(answers[name], [ok for ok, _ in v]))
        names = [n for n, _ in variants]
        for n in names:
            dom = {}
            for k, ok in res[n].items():
                dom.setdefault(qby[k]["domain"], []).append(ok)
            acc = sum(sum(x) / len(x) for x in dom.values()) / len(dom)
            flips = [(k, int(res[names[0]][k]), int(ok)) for k, ok in res[n].items() if ok != res[names[0]][k]]
            print(f"[{mode}] {n}: {100 * acc:.1f} {({d: round(sum(x) / len(x), 2) for d, x in dom.items()})} | flips vs {names[0]}: {flips}", flush=True)
        bytype = {}
        for k in res[names[0]]:
            bytype.setdefault(qby[k].get("question_type", "?"), []).append([res[n][k] for n in names])
        print(f"[{mode}] by type ({'/'.join(names)}): " + " | ".join(
            f"{t} n={len(v)}: " + "/".join(f"{100 * sum(c[i] for c in v) / len(v):.0f}" for i in range(len(names)))
            for t, v in sorted(bytype.items())), flush=True)
        print(f"[{mode}] missed by every variant: {[k for k in res[names[0]] if not any(res[n][k] for n in names)]}", flush=True)


if __name__ == "__main__":
    main_()
