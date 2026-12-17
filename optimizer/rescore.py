"""Re-score candidate harness prompts under the LLM judge before a new search, to pick its seed.

    python -m optimizer.rescore --task-model olmo-3.1:32b-instruct --questions 20 \
        --prompt base=prompts/base_prompt.txt --prompt gepa=prompts/gepa_v3_best_lexical.txt \
        --routes map_elites=prompts/map_elites_routes.json

Uses the same split as gepa_run / map_elites_run: the 8 Pareto-val questions first, then training
questions, so the result is comparable with both. Writes results/rescore.json and copies the winner
(a plain prompt, or for routes the generalist prompt of its largest cell) to prompts/best_seed.txt.
"""

import argparse
import json
import random
import sys
from pathlib import Path

from optimizer.fitness import score_answers
from optimizer.harness import Harness
from optimizer.judge import Judge
from optimizer.qa_data import build_style_pools
from submission.agent_tools import classify_question
from submission.paperdb import DEFAULT_DB_PATH, PaperDB

ROOT = Path(__file__).resolve().parent.parent


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-model", default="qwen2.5:3b")
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--prompt", action="append", default=[], help="name=path of a prompt file")
    ap.add_argument("--routes", action="append", default=[], help="name=path of a {qtype: prompt} JSON")
    ap.add_argument("--questions", type=int, default=20)
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--pre-k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=29)
    a = ap.parse_args()

    db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
    harness = Harness(db, pre_k=a.pre_k, max_tool_rounds=1, max_tokens=a.max_tokens)
    judge = Judge(a.judge_model or a.task_model)
    pools = build_style_pools(db, a.pool, "gemma3:4b")
    rng = random.Random(a.seed)  # identical split to gepa_run / map_elites_run
    for pool in pools.values():
        rng.shuffle(pool)
    half = a.val // 2
    valset = pools["dones"][:half] + pools["ai"][:half]
    trainset = pools["dones"][half:] + pools["ai"][half:]
    rng.shuffle(trainset)
    items = (valset + trainset)[:a.questions]

    candidates = {}
    for spec in a.prompt:
        name, path = spec.split("=", 1)
        if Path(path).exists():
            text = Path(path).read_text(encoding="utf-8").strip()
            candidates[name] = lambda q, t=text: t
    for spec in a.routes:
        name, path = spec.split("=", 1)
        if Path(path).exists():
            routes = json.loads(Path(path).read_text(encoding="utf-8"))
            fallback = routes.get("factual") or next(iter(routes.values()))
            candidates[name] = lambda q, r=routes, f=fallback: r.get(classify_question(q), f)
    print(f"rescoring {', '.join(candidates)} on {len(items)} questions with judge {judge.model}", flush=True)

    golds, questions = [it["answer"] for it in items], [it["question"] for it in items]
    report = {}
    for name, pick in candidates.items():
        runs = [harness.run(a.task_model, pick(q), q) for q in questions]
        preds = [r["scored_answer"] for r in runs]
        js, why = judge.score(questions, preds, golds, db.embed)
        lex = score_answers(preds, golds, db.embed)
        report[name] = {"judge": sum(js) / len(js), "judge_val": sum(js[:a.val]) / a.val,
                        "lexical": sum(lex) / len(lex), "self_directed": sum(bool(r.get("self_directed")) for r in runs) / len(runs),
                        "answer_words": sum(len(p.split()) for p in preds) / len(preds),
                        "per_question": [{"q": q[:100], "judge": s, "why": w} for q, s, w in zip(questions, js, why)]}
        r = report[name]
        print(f"  {name:12s} judge {r['judge']:.4f} (val {r['judge_val']:.4f}) | lexical {r['lexical']:.4f} | "
              f"own tool use {r['self_directed']:.0%} | {r['answer_words']:.0f} words", flush=True)

    best = max(report, key=lambda n: report[n]["judge"])
    print(f"-> best under the judge: {best}")
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "rescore.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    seed = candidates[best]("")  # a plain prompt, or the routes' fallback prompt
    (ROOT / "prompts" / "best_seed.txt").write_text(seed, encoding="utf-8")


if __name__ == "__main__":
    main()
