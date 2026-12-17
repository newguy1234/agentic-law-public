"""Multi-task MAP-Elites (Mouret & Maguire, 2020) for the harness base prompt: the GA rival of gepa_run.

    python -m optimizer.map_elites_run --task-model olmo-3.1:32b-instruct --budget 300

The archive has one cell per question type (as `classify_question` sees it at answer time). Each cell
keeps its elite prompt, scored on a fixed set of that type's training questions. An iteration picks a
cell (UCB on how often it improved), mutates its elite with a reflective LLM rewrite of that cell's
failures - or crosses it with another cell's elite (GA crossover) - and the child replaces the elite if
it scores higher on the cell's questions. Writers are the same UCB ensemble of small LLMs + the task
model as in gepa_run. Same data split, Pareto-val questions and answer budget as gepa_run, so the final
val scores are directly comparable: a routed prompt (each val question answered with its type's elite)
versus the seed prompt.
"""

import argparse
import json
import math
import random
import re
import sys
import time
from pathlib import Path

from optimizer.evolve import LeakGuard
from optimizer.fitness import score_answers
from optimizer.gepa_run import MultiReflectionLM, missing_facts
from optimizer.harness import Harness
from optimizer.judge import Judge
from optimizer.llm import complete
from optimizer.qa_data import build_style_pools, load_challenge_samples
from submission.agent_tools import classify_question
from submission.paperdb import DEFAULT_DB_PATH, PaperDB

ROOT = Path(__file__).resolve().parent.parent
_BLOCK = re.compile(r"```(?:[a-z]*\n)?(.*?)```", re.S)

REFLECT = """I provided an assistant with the following instruction (its system prompt) for answering \
{qtype} questions about scientific documents, using search tools over a paper database:
```
{prompt}
```
Here are {qtype} questions it answered with this instruction, the answers, and feedback:

{examples}

Your task: write an improved instruction. Read the feedback carefully: find what the answers miss or \
get wrong compared with the references (facts, numbers, structure, tool use) and change the instruction \
so the assistant fixes these failures on new {qtype} questions in general - do not mention these \
specific questions, papers or facts. Keep it concise (under 180 words).{crossover}
Provide the new instruction within ``` blocks."""

CROSSOVER = """

Another instruction, the best one found for {other_type} questions, is:
```
{other}
```
Recombine the strongest parts of both instructions (do not just concatenate them)."""


class Archive:
    """One elite prompt per question-type cell, with per-question score caching."""

    def __init__(self, cells: dict[str, list[dict]]):
        self.cells = cells  # qtype -> fixed evaluation questions
        self.elite: dict[str, str] = {}
        self.fitness: dict[str, float] = {}
        self.details: dict[str, list[dict]] = {}
        self.tries = {c: 0 for c in cells}
        self.wins = {c: 0 for c in cells}

    def pick(self, rng: random.Random, c: float = 0.8) -> str:
        untried = [k for k in self.cells if self.tries[k] == 0]
        if untried:
            return rng.choice(untried)
        total = sum(self.tries.values())
        # favour cells that keep improving, and cells with low fitness (most headroom)
        return max(self.cells, key=lambda k: self.wins[k] / self.tries[k] + (1 - self.fitness[k]) * 0.5
                   + c * math.sqrt(math.log(total) / self.tries[k]))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-model", default="qwen2.5:3b")
    ap.add_argument("--reflection-models", default="qwen2.5:3b,gemma3:4b,phi4-mini,llama3.2:3b")
    ap.add_argument("--no-task-reflector", action="store_true")
    ap.add_argument("--budget", type=int, default=300, help="max answers, val evaluation included")
    ap.add_argument("--val", type=int, default=8)
    ap.add_argument("--per-cell", type=int, default=4, help="fixed training questions per cell")
    ap.add_argument("--crossover", type=float, default=0.35)
    ap.add_argument("--seed-prompt", default=str(ROOT / "prompts" / "base_prompt.txt"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=29)
    ap.add_argument("--metric", choices=["judge", "lexical"], default="judge")
    ap.add_argument("--judge-model", default=None, help="judge LLM (default: the task model)")
    ap.add_argument("--pre-k", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--seed-routes", default=None, help="JSON {qtype: prompt} to start the cells from")
    ap.add_argument("--check-model", help="ignored (accepted so gepa_run command lines work unchanged)")
    a = ap.parse_args()
    out = ROOT / "results" / "map_elites"
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "evaluations.jsonl").open("a", encoding="utf-8")

    db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
    harness = Harness(db, pre_k=a.pre_k, max_tool_rounds=1, max_tokens=a.max_tokens)
    judge = Judge(a.judge_model or a.task_model) if a.metric == "judge" else None

    def grade(questions, preds, golds):
        if judge:
            return judge.score(questions, preds, golds, db.embed)
        return score_answers(preds, golds, db.embed), [""] * len(preds)
    # identical split to gepa_run (same seed, same shuffles) -> same Pareto-val questions
    pools = build_style_pools(db, a.pool, "gemma3:4b")
    rng = random.Random(a.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    half = a.val // 2
    valset = pools["dones"][:half] + pools["ai"][:half]
    trainset = pools["dones"][half:] + pools["ai"][half:]
    rng.shuffle(trainset)

    by_type: dict[str, list[dict]] = {}
    for item in trainset:
        by_type.setdefault(classify_question(item["question"]), []).append(item)
    cells = {t: qs[:a.per_cell] for t, qs in by_type.items() if len(qs) >= 2}
    archive = Archive(cells)
    guard = LeakGuard(load_challenge_samples())
    seed_prompt = Path(a.seed_prompt).read_text(encoding="utf-8").strip()
    members = [m.strip() for m in a.reflection_models.split(",") if m.strip()]
    if not a.no_task_reflector and a.task_model not in members:
        members.append(a.task_model)
    writers = MultiReflectionLM(members, seed=a.seed)
    used = 0

    def evaluate(prompt: str, items: list[dict]) -> tuple[float, list[dict]]:
        nonlocal used
        details = []
        for it in items:
            run = harness.run(a.task_model, prompt, it["question"])
            (s,), (why,) = grade([it["question"]], [run["scored_answer"]], [it["answer"]])
            used += 1
            details.append({"question": it["question"], "gold": it["answer"], "answer": run["scored_answer"],
                            "trace": run["trace"], "score": float(s), "judge": why,
                            "self_directed": run.get("self_directed")})
        mean = sum(d["score"] for d in details) / len(details)
        log.write(json.dumps({"t": time.time(), "prompt": prompt[:200], "scores": [d["score"] for d in details],
                              "diag": [{"self_directed": d["self_directed"], "tools": d["trace"],
                                        "answer_words": len(d["answer"].split()), "judge": d["judge"]}
                                       for d in details]}) + "\n")
        log.flush()
        return mean, details

    print(f"MAP-Elites | task model {a.task_model} | writers {', '.join(members)} | budget {a.budget} answers | "
          f"cells {', '.join(f'{t}:{len(q)}' for t, q in cells.items())} | {len(valset)} Pareto-val questions | "
          f"metric {a.metric}", flush=True)
    t0 = time.time()
    seeds = json.loads(Path(a.seed_routes).read_text(encoding="utf-8")) if a.seed_routes else {}
    for t, items in cells.items():  # every cell starts from the seed prompt (or its routed seed)
        start = seeds.get(t, seed_prompt)
        archive.fitness[t], archive.details[t] = evaluate(start, items)
        archive.elite[t] = start
        print(f"  seed on {t}: {archive.fitness[t]:.4f}", flush=True)

    reserve = 2 * len(valset)  # final routed-vs-seed check on the val questions
    it_no = 0
    while used + a.per_cell + reserve <= a.budget:
        it_no += 1
        cell = archive.pick(rng)
        archive.tries[cell] += 1
        parent = archive.elite[cell]
        examples = "\n\n".join(
            f"### Example {i + 1}\nQuestion: {d['question']}\nAnswer: {d['answer'][:1200] or '(empty)'}\n"
            f"Feedback: score {d['score']:.2f} (1.0 = correct and complete). "
            f"{'Judge: ' + d['judge'] + ' ' if d.get('judge') else ''}Reference: {d['gold'][:600]}\n"
            f"Missing key facts: {', '.join(missing_facts(d['answer'], d['gold'])) or 'none'}. "
            f"Tools used: {', '.join(d['trace']) or 'none'}."
            for i, d in enumerate(sorted(archive.details[cell], key=lambda d: d["score"])))
        others = [t for t in cells if t != cell and archive.elite[t] != parent]
        cross = ""
        if others and rng.random() < a.crossover:
            other_type = max(others, key=lambda t: archive.fitness[t])
            cross = CROSSOVER.format(other_type=other_type, other=archive.elite[other_type])
        writer = writers.choose()
        writers.trials[writer] += 1
        print(f"Iteration {it_no}: cell {cell} ({archive.fitness[cell]:.4f}) | writer {writer}"
              f"{' + crossover' if cross else ''}", flush=True)
        reply = complete(writer, REFLECT.format(qtype=cell, prompt=parent, examples=examples, crossover=cross),
                         temperature=0.7, max_tokens=900)
        blocks = [b.strip() for b in _BLOCK.findall(reply) if len(b.strip()) > 40]
        child = blocks[-1] if blocks else reply.strip()
        if len(child) < 40 or child == parent:
            print("  no usable proposal", flush=True)
            continue
        leak = guard.leaks(child)
        if leak:
            print(f"  rejected by leak guard: {leak}", flush=True)
            continue
        score, details = evaluate(child, cells[cell])
        if score > archive.fitness[cell]:
            print(f"  NEW ELITE for {cell}: {archive.fitness[cell]:.4f} -> {score:.4f}", flush=True)
            archive.elite[cell], archive.fitness[cell], archive.details[cell] = child, score, details
            archive.wins[cell] += 1
            writers.accepts[writer] += 1
        else:
            print(f"  child {score:.4f} <= elite {archive.fitness[cell]:.4f}", flush=True)
        print(f"  answers used {used}/{a.budget} | {(time.time() - t0) / 60:.0f} min", flush=True)

    # final, directly comparable with gepa_run: routed elites vs seed on the same val questions
    routes = {t: archive.elite[t] for t in cells}
    routed = lambda q: routes.get(classify_question(q), seed_prompt)
    runs_r = [harness.run(a.task_model, routed(v["question"]), v["question"]) for v in valset]
    runs_s = [harness.run(a.task_model, seed_prompt, v["question"]) for v in valset]
    used += 2 * len(valset)
    golds = [v["answer"] for v in valset]
    qs = [v["question"] for v in valset]
    val_routed = sum(grade(qs, [r["scored_answer"] for r in runs_r], golds)[0]) / len(valset)
    val_seed = sum(grade(qs, [r["scored_answer"] for r in runs_s], golds)[0]) / len(valset)
    print(f"\nMAP-Elites done in {(time.time() - t0) / 60:.0f} min, {used} answers; "
          f"val: seed {val_seed:.4f} -> routed elites {val_routed:.4f}", flush=True)
    for t in cells:
        changed = "evolved" if routes[t] != seed_prompt else "seed"
        print(f"  {t:12s} cell fitness {archive.fitness[t]:.4f} ({changed}, {archive.wins[t]}/{archive.tries[t]} improvements)")
    print("writers:", json.dumps(writers.report()))
    (ROOT / "prompts" / "map_elites_routes.json").write_text(json.dumps(routes, indent=2), encoding="utf-8")
    summary = {"task_model": a.task_model, "answers_used": used, "val_seed": val_seed, "val_routed": val_routed,
               "cells": {t: {"fitness": archive.fitness[t], "improvements": archive.wins[t],
                             "tries": archive.tries[t], "prompt": routes[t]} for t in cells},
               "writers": writers.report()}
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (ROOT / "prompts" / "map_elites_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
