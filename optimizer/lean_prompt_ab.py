"""Paired end-to-end prompt evaluation for the active one-call submission.

Uses the same retrieved context and model for the v52 prompt and the current evidence-first prompt.
QASA composition answers provide a proxy reference, not the competition's hidden judge.

Example, from the project root with Ollama serving the selected model:
    python optimizer/lean_prompt_ab.py --n 50 --model olmo-3:7b-instruct
"""

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QASA = ROOT / "data" / "benchmarks" / "qasa"
# main.py defaults to offline Hugging Face loading for the competition runtime. This local
# evaluation needs the real tokenizer once, so allow its initial cache download explicitly.
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"
sys.path.insert(0, str(ROOT))

from optimizer import ollama_shim  # noqa: E402

V52_PROMPT = (
    "You are a scientific expert. Answer the question accurately and concisely. Use the numbered context "
    "excerpts when they are relevant; if they do not contain the answer, rely on your own knowledge. "
    "Do not mention the excerpts or their numbers."
)


def load_qasa(n: int, seed: int) -> list[dict]:
    data = list(json.loads((QASA / "testset_answerable_1554_v1.1.json").read_text(encoding="utf-8")).values())
    available = {p.stem for p in (QASA / "pdfs").glob("*.pdf")}
    rows = [x for x in data if x.get("arxiv_id") and x["arxiv_id"].strip().replace("/", "_") in available
            and x.get("composition", "").strip()
            and any(len(e.get("context", "").split()) >= 15 for e in x.get("evidential_info", []))]
    random.Random(seed).shuffle(rows)
    per_paper: dict[str, int] = {}
    selected = []
    for x in rows:
        paper = x["paper_id"]
        if per_paper.get(paper, 0) >= 4:
            continue
        per_paper[paper] = per_paper.get(paper, 0) + 1
        selected.append({
            "id": f"{paper}#{x['question_id']}",
            "domain": "QASA",
            "question_type": x.get("question_type", ""),
            "question": x["question"],
            "answer": x["composition"],
            "arxiv_id": x["arxiv_id"].strip().replace("/", "_"),
        })
        if len(selected) >= n:
            break
    return selected


def save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model", default="olmo-3-qasa-verified", help="Ollama answer model")
    ap.add_argument("--hf-model", default="allenai/Olmo-3-7B-Instruct", help="Tokenizer/chat-template id")
    ap.add_argument("--ollama-url", default="http://localhost:11434")
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--ollama-num-batch", type=int, default=None,
                    help="Optional Ollama prompt batch size; lower values reduce GPU memory use")
    ap.add_argument("--max-new-tokens", type=int, default=2048)
    ap.add_argument("--context-order", choices=("edges", "source"), default="edges",
                    help="Context passage ordering to evaluate")
    ap.add_argument("--context-orders", nargs="+", choices=("edges", "source"), default=None,
                    help="Compare multiple context orders in one indexed run")
    ap.add_argument("--prompt-variants", nargs="+", choices=("v52", "v53", "v54", "v55"), default=None,
                    help="Prompt variants to generate; defaults to baseline v52 and active evidence-first v53")
    ap.add_argument("--question-ids", nargs="+", default=None,
                    help="Restrict generation to selected IDs in the seeded QASA sample")
    ap.add_argument("--kb-k", type=int, default=0,
                    help="Bundled-paper candidates added to each context (0 disables that source)")
    ap.add_argument("--corpus", default=str(QASA / "pdfs"))
    ap.add_argument("--out", default=str(ROOT / "results" / "lean_prompt_ab"))
    args = ap.parse_args()

    questions = load_qasa(args.n, args.seed)
    if args.question_ids:
        wanted = set(args.question_ids)
        questions = [q for q in questions if q["id"] in wanted]
        missing = wanted - {q["id"] for q in questions}
        if missing:
            raise SystemExit(f"Question IDs not found in the selected sample: {sorted(missing)}")
    if not questions:
        raise SystemExit("No QASA questions with local source PDFs and reference compositions were found.")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    save(out_dir / "questions.json", questions)
    context_orders = list(dict.fromkeys(args.context_orders or [args.context_order]))
    multi_order = len(context_orders) > 1

    ollama_shim.install(args.model, url=args.ollama_url, num_ctx=args.num_ctx,
                        num_batch=args.ollama_num_batch)
    sys.path.insert(0, str(ROOT / "submission"))
    import main as submission  # noqa: E402
    import torch  # noqa: E402

    submission.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    submission.MAX_NEW_TOKENS = args.max_new_tokens
    submission.RETRIEVAL_CONTEXT_TOKENS = 9000
    submission.ARXIV_K = args.kb_k
    tokenizer, model = submission._load(args.hf_model)
    corpus_dir = str(Path(args.corpus).resolve())
    all_prompts = {
        "v52_baseline": V52_PROMPT,
        "v53_evidence": (ROOT / "submission" / "system_prompt.txt").read_text(encoding="utf-8").strip(),
        "v54_concise": (ROOT / "prompts" / "v54_concise_fact.txt").read_text(encoding="utf-8").strip(),
        "v55_paper_faithful": (ROOT / "prompts" / "v55_paper_faithful.txt").read_text(encoding="utf-8").strip(),
    }
    variants = list(dict.fromkeys(args.prompt_variants or ("v52", "v53")))
    prompts = {
        name: prompt for name, prompt in all_prompts.items()
        if any(name.startswith(f"{variant}_") for variant in variants)
    }
    results = {}

    def answer_path(name: str, order: str) -> Path:
        suffix = f"_{order}" if multi_order else ""
        return out_dir / f"answers_{name}{suffix}.json"

    for order in context_orders:
        for name in prompts:
            path = answer_path(name, order)
            existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"results": []}
            results[(order, name)] = {str(r["id"]): r for r in existing.get("results", [])}

    for i, q in enumerate(questions, 1):
        qid = str(q["id"])
        for order in context_orders:
            if all(qid in results[(order, name)] for name in prompts):
                continue
            submission.CONTEXT_ORDER = order
            context = submission._build_context(q["question"], corpus_dir, tokenizer)
            for name in prompts:
                rows = results[(order, name)]
                if qid in rows:
                    continue
                before = dict(ollama_shim.STATS)
                submission.LEAN_PROMPT = prompts[name]
                t0 = time.time()
                answer = submission._lean_answer(q["question"], context, tokenizer, model)
                stats = {k: ollama_shim.STATS[k] - before[k] for k in ollama_shim.STATS}
                if stats["calls"] == 0:
                    raise RuntimeError(
                        f"No model generation completed for {qid} ({name}, {order}); refusing to save an invalid row. "
                        "Check the Ollama error above before rerunning."
                    )
                rows[qid] = {
                    "id": q["id"], "domain": q["domain"], "question_type": q["question_type"],
                    "answer": answer, "seconds": time.time() - t0,
                    "llm": {k: stats[k] for k in ("calls", "prompt_tokens", "generated_tokens", "seconds")},
                }
                ordered = [rows[str(row["id"])] for row in questions if str(row["id"]) in rows]
                payload = {"package": name, "context_order": order,
                           "total_seconds": sum(r["seconds"] for r in ordered), "results": ordered}
                save(answer_path(name, order), payload)
                print(f"[{name}/{order}] {i}/{len(questions)} {payload['total_seconds']:.0f}s; "
                      f"{len(answer.split())} answer words", flush=True)

    print(f"Saved paired answers and references under {out_dir}")
    print("Judge with: python kaggle/e2e_judge.py <out>/questions.json <out> <judge_ollama_model>")


if __name__ == "__main__":
    main()
