"""Paired gold-evidence retrieval check for the active lean submission.

Runs the same QASA questions and corpus with the bundled paper-index passages disabled/enabled.
This measures whether the packed answer context contains annotated evidence, not whether final answers
are correct. Run from the project root, e.g.:
    python optimizer/lean_retrieval_eval.py --n 200 --kb-k 0 4
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QASA = ROOT / "data" / "benchmarks" / "qasa"
sys.path.insert(0, str(ROOT / "submission"))
import main as submission  # noqa: E402


def shingles(text: str, n: int = 6) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(tokens[i:i + n]) for i in range(max(0, len(tokens) - n + 1))}


def load_questions(n: int, seed: int) -> list[dict]:
    data = list(json.loads((QASA / "testset_answerable_1554_v1.1.json").read_text(encoding="utf-8")).values())
    available = {p.stem for p in (QASA / "pdfs").glob("*.pdf")}
    rows = [q for q in data if q.get("arxiv_id")
            and q["arxiv_id"].strip().replace("/", "_") in available
            and any(len(e.get("context", "").split()) >= 15 for e in q.get("evidential_info", []))]
    random.Random(seed).shuffle(rows)
    selected, per_paper = [], {}
    for q in rows:
        paper = q["paper_id"]
        if per_paper.get(paper, 0) >= 4:
            continue
        per_paper[paper] = per_paper.get(paper, 0) + 1
        selected.append(q)
        if len(selected) >= n:
            break
    return selected


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kb-k", type=int, nargs="+", default=[0, 4])
    ap.add_argument("--fuzzy-acronyms", nargs="+", choices=("off", "on"), default=["off"],
                    help="Compare exact lookup with unique adjacent-letter acronym typo recovery")
    ap.add_argument("--question-ids", nargs="+", default=None,
                    help="Restrict scoring to selected paper_id#question_id values from the seeded sample")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "lean_retrieval_eval.json")
    args = ap.parse_args()

    questions = load_questions(args.n, args.seed)
    if args.question_ids:
        wanted = set(args.question_ids)
        questions = [q for q in questions if f"{q['paper_id']}#{q['question_id']}" in wanted]
        missing = wanted - {f"{q['paper_id']}#{q['question_id']}" for q in questions}
        if missing:
            raise SystemExit(f"Question ids not found in the selected sample: {sorted(missing)}")
    if not questions:
        raise SystemExit("No QASA questions with local source PDFs and evidence annotations were found.")
    import torch
    from transformers import AutoTokenizer

    submission.DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained("allenai/Olmo-3-7B-Instruct")
    corpus_dir = str(QASA / "pdfs")
    reports = {"n": len(questions), "papers": len({q["paper_id"] for q in questions}), "variants": {}}

    for fuzzy in args.fuzzy_acronyms:
        submission.FUZZY_ACRONYMS = fuzzy == "on"
        for key, value in submission._cache.items():
            if isinstance(key, tuple) and key[0] == "toolbox":
                value.fuzzy_acronyms = submission.FUZZY_ACRONYMS
        submission._CONTEXT_SELECTION_CACHE.clear()
        for kb_k in args.kb_k:
            submission.ARXIV_K = kb_k
            hits, coverages, token_counts, per_question = [], [], [], []
            t0 = time.time()
            for i, q in enumerate(questions, 1):
                context = submission._build_context(q["question"], corpus_dir, tokenizer)
                found = []
                for item in q.get("evidential_info", []):
                    text = item.get("context", "")
                    if len(text.split()) < 15:
                        continue
                    gold = shingles(text)
                    found.append(bool(gold) and len(gold & shingles(context)) / len(gold) >= 0.5)
                qhit = any(found)
                coverage = sum(found) / len(found) if found else 0.0
                hits.append(qhit)
                coverages.append(coverage)
                token_counts.append(len(tokenizer(context, add_special_tokens=False)["input_ids"]))
                per_question.append({"id": f"{q['paper_id']}#{q['question_id']}",
                                     "gold_evidence_hit": qhit, "evidence_coverage": coverage})
                if i % 25 == 0:
                    print(f"fuzzy={fuzzy} kb={kb_k} {i}/{len(questions)}", flush=True)
            elapsed = time.time() - t0
            variant = f"kb{kb_k}_fuzzy_{fuzzy}"
            reports["variants"][variant] = {
                "gold_evidence_hit": sum(hits) / len(hits),
                "evidence_coverage": sum(coverages) / len(coverages),
                "mean_context_tokens": sum(token_counts) / len(token_counts),
                "seconds_per_question": elapsed / len(questions),
                "hit_by_question": hits,
                "question_results": per_question,
            }
            r = reports["variants"][variant]
            print(f"{variant}: hit {100*r['gold_evidence_hit']:.1f}% | coverage {100*r['evidence_coverage']:.1f}% | "
                  f"{r['mean_context_tokens']:.0f} tokens | {r['seconds_per_question']:.2f}s/q", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(reports, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
