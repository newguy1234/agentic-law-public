"""GEPA (reflective prompt evolution, Agrawal et al., ICLR 2026) for the harness base prompt.

    .venv\\Scripts\\python.exe -m optimizer.gepa_run                       # proxy search + OLMo check
    .venv\\Scripts\\python.exe -m optimizer.gepa_run --budget 60 --task-model olmo-3:7b-instruct

Far cheaper than the population GA: one reflection LLM; each proposal is first tried on a 3-question
minibatch and only scored on the full Pareto validation set if it beats its parent there; reflection
is driven by rich textual feedback (reference answer, missing facts, tools used) instead of random edits.
Uses the official `gepa` library with an adapter around our real harness (tools, forced research step,
citations), so the prompt is optimised exactly as the submission runs it.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import gepa
from gepa.core.adapter import EvaluationBatch

from optimizer.evolve import LeakGuard
from optimizer.fitness import score_answers
from optimizer.harness import Harness
from optimizer.judge import Judge
from optimizer.llm import complete
from optimizer.qa_data import build_style_pools, load_challenge_samples
from submission.agent_tools import CONTINUE_INSTRUCTION, FINAL_INSTRUCTION, RESEARCH_INSTRUCTION, TURN_KEYS
from submission.paperdb import DEFAULT_DB_PATH, PaperDB

ROOT = Path(__file__).resolve().parent.parent
COMPONENT = "system_prompt"
# what each evolvable component does, shown to the reflection LM (the per-turn ones are run_agent's TURN_KEYS)
ROLES = {
    "system_prompt": "the system prompt: how the assistant should research and write its answers",
    "research": "the user-turn instruction of the FORCED RESEARCH STEP, sent before any answer. It must still "
                "make the assistant reply ONLY with one to three tool command lines (e.g. DEEP_SEARCH: ..., "
                "GREP: ...) and nothing else; improve which searches it asks for and how it picks key terms",
    "continue": "the instruction after the first tool results: the assistant may run one to three more tool "
                "command lines (and nothing else) OR write the final answer; it decides when evidence suffices",
    "final": "the instruction that asks for the final answer after the last tool results",
}
_NUM = re.compile(r"\d+(?:[.,]\d+)?")
_WORD = re.compile(r"[A-Za-z][A-Za-z\-]{3,}")
STOP = set("that this with from were have which their there about these those into also than when what where "
           "would could should being been they them then such only most more each over under after before".split())


def missing_facts(answer: str, gold: str, k: int = 8) -> list[str]:
    """Numbers and distinctive terms of the reference answer that the answer does not contain."""
    a = answer.lower()
    nums = [n for n in dict.fromkeys(_NUM.findall(gold)) if n not in a]
    words = [w for w in dict.fromkeys(_WORD.findall(gold)) if w.lower() not in STOP and w.lower() not in a]
    return (nums + sorted(words, key=len, reverse=True))[:k]


class HarnessAdapter:
    """GEPA adapter: candidate = {"system_prompt": text}; data = style-matched QA items."""

    propose_new_texts = None  # newer gepa versions read this; None = use the reflection LM

    def __init__(self, harness: Harness, model: str, guard: LeakGuard, embed, log_path: Path,
                 reflector: "MultiReflectionLM | None" = None, val_size: int = 0, judge: Judge | None = None):
        self.harness, self.model, self.guard, self.embed = harness, model, guard, embed
        self.judge = judge
        self.reflector, self.val_size = reflector, val_size
        self.log = log_path.open("a", encoding="utf-8")
        self.calls = 0

    def evaluate(self, batch, candidate, capture_traces=False):
        prompt = candidate[COMPONENT]
        instructions = {k: v for k, v in candidate.items() if k != COMPONENT}
        key = json.dumps(candidate, sort_keys=True)
        full_val = len(batch) == self.val_size
        if self.reflector:
            self.reflector.observe(key, full_val=full_val)
        leak = next((hit for hit in map(self.guard.leaks, candidate.values()) if hit), None)
        outputs, scores, trajectories = [], [], []
        for item in batch:
            if leak:  # quotes / names the held-out samples: can never win
                run = {"answer": "", "scored_answer": "", "trace": [f"rejected by leak guard: {leak}"]}
                score = 0.0
            else:
                run = self.harness.run(self.model, prompt, item["question"], instructions=instructions or None)
                if self.judge:
                    (score,), (run["judge"],) = self.judge.score([item["question"]], [run["scored_answer"]],
                                                                 [item["answer"]], self.embed)
                else:
                    score = score_answers([run["scored_answer"]], [item["answer"]], self.embed)[0]
                self.calls += 1
            outputs.append(run["answer"])
            scores.append(float(score))
            trajectories.append({"question": item["question"], "gold": item["answer"], "answer": run["scored_answer"],
                                 "trace": run["trace"], "score": float(score), "type": item.get("question_type", ""),
                                 "judge": run.get("judge", ""), "self_directed": run.get("self_directed")})
        if self.reflector and full_val and not leak:
            for comp, text in candidate.items():
                self.reflector.record_val(text, scores, comp)
        self.log.write(json.dumps({"t": time.time(), "prompt": prompt[:200], "scores": scores,
                                   "diag": [{"self_directed": t["self_directed"], "tools": t["trace"],
                                             "answer_words": len(t["answer"].split()), "judge": t["judge"]}
                                            for t in trajectories]}) + "\n")
        self.log.flush()
        return EvaluationBatch(outputs=outputs, scores=scores, trajectories=trajectories if capture_traces else None)

    def make_reflective_dataset(self, candidate, eval_batch, components_to_update):
        records = []
        for t in eval_batch.trajectories or []:
            missed = missing_facts(t["answer"], t["gold"])
            judged = f"Judge's verdict: {t['judge']}" + chr(10) if t.get("judge") else ""
            feedback = (f"Score {t['score']:.2f} (1.0 = correct and complete). " + judged +
                        f"Reference answer: {t['gold'][:700]}\n"
                        f"Key facts from the reference missing in the answer: {', '.join(missed) if missed else 'none'}.\n"
                        f"Tools the model used: {', '.join(t['trace']) or 'none'}.")
            records.append({"Inputs": f"[{t['type']} question] {t['question']}",
                            "Generated Outputs": t["answer"][:1500] or "(empty answer)",
                            "Feedback": feedback})
        out = {}
        for c in components_to_update:
            role = {"Instruction being improved": ROLES.get(c, c)} if len(candidate) > 1 else {}
            out[c] = [{**role, **r} for r in records]
        return out


class MultiReflectionLM:
    """GEPA's reflection model as an ensemble of small local LLMs with UCB credit assignment.

    Each reflection call is answered by one ensemble member, chosen by UCB on its acceptance rate:
    a proposal counts as accepted when GEPA's minibatch test passes and it is sent to the full
    Pareto-validation evaluation. Members whose proposals pass get more turns; the others keep
    being explored. (The diversity of several model families, at GEPA's cost.)"""

    def __init__(self, models: list[str], c: float = 0.6, seed: int = 0, crossover_rate: float = 0.35,
                 max_tokens: int = 900):
        import math
        self.models, self.c, self.math = models, c, math
        self.crossover_rate, self.max_tokens = crossover_rate, max_tokens
        self.trials = {m: 0 for m in models}
        self.accepts = {m: 0 for m in models}
        self.pending: str | None = None  # model whose proposal has not been evaluated yet
        self.author: dict[str, str] = {}  # proposed prompt -> model that wrote it
        self.credited: set[str] = set()
        self.val: dict[str, list[float]] = {}  # component text -> per-question Pareto-val scores
        self.comp: dict[str, str] = {}  # component text -> which component it is
        self.rng = random.Random(seed)

    def record_val(self, prompt: str, scores: list[float], comp: str = COMPONENT):
        if prompt not in self.val or sum(scores) > sum(self.val[prompt]):  # a text shared by candidates keeps its best
            self.val[prompt] = list(scores)
        self.comp[prompt] = comp

    def partner(self, reflection_prompt: str) -> str | None:
        """GA-style complementary crossover partner: among validated texts of the same component, the one
        that wins the most val questions the parent (the text GEPA is reflecting on) loses."""
        parents = [p for p in self.val if p in reflection_prompt]
        if not parents:
            return None
        parent = max(parents, key=len)
        base = self.val[parent]
        best, best_key = None, (0, 0.0)
        for p, s in self.val.items():
            if p == parent or self.comp.get(p) != self.comp.get(parent):
                continue
            key = (sum(a > b + 1e-9 for a, b in zip(s, base)), sum(s) / len(s))
            if key[0] > 0 and key > best_key:
                best, best_key = p, key
        return best

    def choose(self) -> str:
        untried = [m for m in self.models if self.trials[m] == 0]
        if untried:
            return self.rng.choice(untried)
        total = sum(self.trials.values())
        return max(self.models, key=lambda m: self.accepts[m] / self.trials[m]
                   + self.c * self.math.sqrt(self.math.log(total) / self.trials[m]))

    def __call__(self, prompt):
        if isinstance(prompt, list):
            prompt = "\n\n".join(m.get("content", "") for m in prompt)
        model = self.choose()
        self.pending = model
        other = self.partner(prompt) if self.rng.random() < self.crossover_rate else None
        if other:
            prompt += ("\n\nCROSSOVER: another validated instruction answers some of the questions better "
                       f"than the current one:\n```\n{other}\n```\nWrite the new instruction by recombining the "
                       "strongest parts of both (do not just concatenate them) while fixing the failures above. "
                       "Keep it concise. Provide the new instruction within ``` blocks.")
        print(f"  reflection by {model}{' (with crossover)' if other else ''}", flush=True)
        return complete(model, prompt, temperature=0.7, max_tokens=self.max_tokens)

    def observe(self, prompt: str, full_val: bool):
        """Called by the adapter for every evaluation: attributes new prompts and credits acceptances."""
        if prompt not in self.author and self.pending:
            self.author[prompt] = self.pending
            self.trials[self.pending] += 1
            self.pending = None
        elif full_val and prompt in self.author and prompt not in self.credited:
            self.credited.add(prompt)
            self.accepts[self.author[prompt]] += 1
            print(f"  proposal by {self.author[prompt]} passed the minibatch test", flush=True)

    def report(self) -> dict:
        return {m: {"proposals": self.trials[m], "accepted": self.accepts[m]} for m in self.models}


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-model", default="qwen2.5:3b", help="model answering during the search (cheap proxy)")
    ap.add_argument("--check-model", default="olmo-3:7b-instruct", help="model for the final best-vs-base check")
    ap.add_argument("--reflection-models", default="qwen2.5:3b,gemma3:4b,phi4-mini,llama3.2:3b",
                    help="small local LLMs that write GEPA's proposals (UCB-allocated)")
    ap.add_argument("--budget", type=int, default=120, help="max answers (metric calls) during the search")
    ap.add_argument("--val", type=int, default=8, help="Pareto validation questions (half DONES, half AI)")
    ap.add_argument("--seed-prompt", default=str(ROOT / "prompts" / "base_prompt.txt"))
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", type=int, default=29, help="style-matched questions per domain (cached in data/qa)")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "results" / "gepa",
                    help="output directory for this run (keeps earlier GEPA runs intact)")
    ap.add_argument("--minibatch", type=int, default=5, help="questions in GEPA's accept test (3 = noisy)")
    ap.add_argument("--no-task-reflector", action="store_true",
                    help="do not add the task model itself to the reflection ensemble")
    ap.add_argument("--crossover", type=float, default=0.35,
                    help="chance a reflection also recombines a complementary validated prompt (GA crossover)")
    ap.add_argument("--metric", choices=["judge", "lexical"], default="judge",
                    help="judge = LLM judge like the challenge (default); lexical = similarity+ROUGE+F1")
    ap.add_argument("--judge-model", default=None, help="judge LLM (default: the task model)")
    ap.add_argument("--pre-k", type=int, default=8, help="pre-retrieved passages (submission uses 12+4)")
    ap.add_argument("--max-tokens", type=int, default=500, help="answer token cap during the search")
    ap.add_argument("--components", default=COMPONENT,
                    help="comma list of texts to evolve: system_prompt plus any of research,continue,final "
                         "(the per-turn instructions of the agent loop)")
    ap.add_argument("--seed-instructions", default=str(ROOT / "prompts" / "instructions.json"),
                    help="JSON with starting per-turn instructions (built-in defaults when missing)")
    a = ap.parse_args()
    out = a.out_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)

    db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
    harness = Harness(db, pre_k=a.pre_k, max_tool_rounds=1, max_tokens=a.max_tokens)
    judge = Judge(a.judge_model or a.task_model) if a.metric == "judge" else None
    pools = build_style_pools(db, a.pool, "gemma3:4b")
    rng = random.Random(a.seed)
    for pool in pools.values():
        rng.shuffle(pool)
    half = a.val // 2
    valset = pools["dones"][:half] + pools["ai"][:half]
    trainset = pools["dones"][half:] + pools["ai"][half:]
    rng.shuffle(trainset)
    guard = LeakGuard(load_challenge_samples())
    seed_prompt = Path(a.seed_prompt).read_text(encoding="utf-8").strip()
    defaults = {"research": RESEARCH_INSTRUCTION.strip(), "continue": CONTINUE_INSTRUCTION.strip(),
                "final": FINAL_INSTRUCTION.strip()}
    if Path(a.seed_instructions).exists():
        defaults.update(json.loads(Path(a.seed_instructions).read_text(encoding="utf-8")))
    comps = [c.strip() for c in a.components.split(",") if c.strip()]
    assert comps[0] == COMPONENT and all(c in TURN_KEYS for c in comps[1:]), f"bad --components {a.components}"
    seed_candidate = {COMPONENT: seed_prompt, **{c: defaults[c] for c in comps[1:]}}
    members = [m.strip() for m in a.reflection_models.split(",") if m.strip()]
    if not a.no_task_reflector and a.task_model not in members:
        members.append(a.task_model)  # strong reflector, already loaded; UCB decides how often it writes
    reflector = MultiReflectionLM(members, seed=a.seed, crossover_rate=a.crossover)
    print(f"GEPA | task model {a.task_model} | reflection ensemble {', '.join(reflector.models)} | budget {a.budget} answers | minibatch {a.minibatch} | crossover {a.crossover} | components {','.join(comps)} | metric {a.metric}{' (' + judge.model + ')' if judge else ''} | "
          f"{len(trainset)} train / {len(valset)} Pareto-val questions | challenge samples untouched", flush=True)

    adapter = HarnessAdapter(harness, a.task_model, guard, db.embed, out / "evaluations.jsonl", reflector, len(valset),
                             judge=judge)
    t0 = time.time()
    result = gepa.optimize(
        seed_candidate=seed_candidate, trainset=trainset, valset=valset, adapter=adapter,
        reflection_lm=reflector, reflection_minibatch_size=a.minibatch,
        candidate_selection_strategy="pareto", use_merge=True, max_merge_invocations=3,
        max_metric_calls=a.budget, run_dir=str(out / "run"), seed=a.seed, display_progress_bar=False,
        raise_on_exception=False)
    best_candidate = dict(result.best_candidate)
    best = best_candidate[COMPONENT]
    best_instr = {k: v for k, v in best_candidate.items() if k != COMPONENT}
    scores = list(result.val_aggregate_scores)
    print(f"\nsearch done in {(time.time() - t0) / 60:.0f} min, {adapter.calls} answers; "
          f"{len(result.candidates)} candidates; val scores: seed {scores[0]:.4f} -> best {max(scores):.4f}", flush=True)
    (ROOT / "prompts" / "gepa_best.txt").write_text(best, encoding="utf-8")
    if best_instr:
        (ROOT / "prompts" / "gepa_best_instructions.json").write_text(json.dumps(best_instr, indent=2), encoding="utf-8")
    print("reflection ensemble:", json.dumps(reflector.report()))
    summary = {"task_model": a.task_model, "reflection_ensemble": reflector.report(), "answers_used": adapter.calls,
               "candidates": len(result.candidates), "val_seed": scores[0], "val_best": max(scores), "best_prompt": best,
               "best_instructions": best_instr, "components": comps}

    def adopt():
        (ROOT / "prompts" / "base_prompt.txt").write_text(best, encoding="utf-8")
        (ROOT / "submission" / "system_prompt.txt").write_text(best, encoding="utf-8")
        if best_instr:
            for path in (ROOT / "prompts" / "instructions.json", ROOT / "submission" / "instructions.json"):
                path.write_text(json.dumps(best_instr, indent=2), encoding="utf-8")

    changed = best_candidate != seed_candidate
    if changed and (a.no_check or a.check_model == a.task_model):
        # searched directly on the target model: adopt if it beat the seed on the Pareto-val questions
        if max(scores) > scores[0]:
            adopt()
            print(f"-> GEPA prompt adopted ({scores[0]:.4f} -> {max(scores):.4f} on {a.task_model})")
    elif changed:  # searched on a proxy: does it transfer to the real model family?
        check = Harness(db, pre_k=a.pre_k, max_tool_rounds=1, max_tokens=a.max_tokens)
        def mean_score(cand):
            instr = {k: v for k, v in cand.items() if k != COMPONENT} or None
            runs = [check.run(a.check_model, cand[COMPONENT], it["question"], instructions=instr) for it in valset]
            preds, golds = [r["scored_answer"] for r in runs], [it["answer"] for it in valset]
            if judge:
                return sum(Judge(a.judge_model or a.check_model).score([it["question"] for it in valset], preds, golds,
                                                                    db.embed)[0]) / len(valset)
            return sum(score_answers(preds, golds, db.embed)) / len(valset)
        base_s, best_s = mean_score(seed_candidate), mean_score(best_candidate)
        summary.update({"check_model": a.check_model, "check_base": base_s, "check_gepa": best_s})
        print(f"{a.check_model} check on the Pareto-val questions: base {base_s:.4f} vs GEPA {best_s:.4f}")
        if best_s > base_s:
            adopt()
            print("-> GEPA prompt adopted as the new base prompt (prompts/base_prompt.txt, submission/system_prompt.txt)")
        else:
            print("-> base prompt kept (GEPA prompt saved in prompts/gepa_best.txt)")
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nGEPA best prompt:\n" + best)
    for k, v in best_instr.items():
        print(f"\nGEPA best {k} instruction:\n{v}")


if __name__ == "__main__":
    main()
