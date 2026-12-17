"""Genetic / hyper-heuristic evolution of the base prompt for a small local Ollama model.

    .venv\\Scripts\\python.exe -m optimizer.evolve --target qwen2.5:1.5b
    .venv\\Scripts\\python.exe -m optimizer.evolve --target olmo2:1b --gens 8 --children 6

Genome      : the base (system) prompt; the tool protocol and pre-retrieval are fixed in the harness.
Fitness     : mean answer score on a dev set of QA pairs (synthetic IFMIF-DONES QA + a rotating public
              corpus such as QASPER), answered by the target model with live DB tool access.
Variation   : LLM operators (ballistic / reflective / crossover / research) run by a mix of local
              optimiser LLMs, followed by an LLM repair pass.
Hyper-heur. : offspring slots per optimiser LLM and operator adapt to the improvements they produce.
Stagnation  : under-used LLMs get explored and the dev set rotates to another similar QA corpus.
Selection   : (mu + lambda) elitist survival with tournament parent selection.
"""

import argparse
import hashlib
import json
import random
import re
import sys
import time
from pathlib import Path

from optimizer import operators
from optimizer.fitness import prompt_length_penalty, score_answers
from optimizer.harness import Harness
from optimizer.hyperheuristic import AdaptiveAllocator
from optimizer.qa_data import ROTATION, build_style_pools, load_challenge_samples, load_synthetic
from submission.paperdb import DEFAULT_DB_PATH, PaperDB, chunk_text

ROOT = Path(__file__).resolve().parent.parent
SUBMISSION_PROMPT = ROOT / "submission" / "system_prompt.txt"
PROMPT_CORPUS = ROOT / "data" / "prompt_corpus.db"

SEED_PROMPTS = [
    # the challenge's zero-shot baseline prompt
    "You are a scientific expert. Answer the following question as accurately and concisely as possible "
    "based on your knowledge.",
    # the current submission prompt (submission/system_prompt.txt)
    (SUBMISSION_PROMPT.read_text(encoding="utf-8").strip() if SUBMISSION_PROMPT.exists() else
     "You are a scientific expert. Answer the question accurately and concisely."),
    # a DCI-style seed (direct corpus interaction, arXiv:2605.05242)
    "You are an expert on the IFMIF-DONES neutron source and on AI research. If the context does not "
    "clearly answer the question, search the documents directly: GREP for the exact names, acronyms and "
    "numbers in the question; if several clues must hold together, use GREP_ALL; then READ the lines "
    "around the best match to verify. Answer in one to three sentences with the exact figures and terms "
    "from the documents.",
    # a hand-written tool-aware seed
    "You are an expert on the IFMIF-DONES neutron source and on AI research papers. Read the context first. "
    "If it does not contain the facts you need, use SEARCH with a short, specific query (use exact "
    "names and acronyms); use DEFINE for unfamiliar acronyms. Then answer in "
    "one to three sentences: state the direct answer first, include exact numbers, units and names from the "
    "sources, and do not add unrelated background.",
    # long-form style seed (matches the reference answers: direct answer, then a grounded explanation)
    "You are an expert on the IFMIF-DONES neutron source and on AI research papers. Use the context and, when "
    "it is not enough, search the documents (SEARCH for topics, GREP for exact names and numbers, READ around "
    "matches). Start with the direct answer, then explain it in a short paragraph or a few numbered points with "
    "the exact values, units, equations and terms from the documents. For calculations, write the formula and "
    "the arithmetic. If the question assumes something the documents contradict, say so and correct it.",
]


def previous_run_prompts(path: Path, k: int = 3) -> list[str]:
    """Top prompts of an earlier run (its last logged generation), used as extra seeds."""
    try:
        last = json.loads(path.read_text(encoding="utf-8").splitlines()[-1])
        return [p["prompt"] for p in last["population"][:k]]
    except (OSError, IndexError, ValueError, KeyError):
        return []


class LeakGuard:
    """Rejects prompts that quote the held-out sample questions/answers or name their specific entities,
    so evolution cannot overfit the prompt to the test questions."""

    GENERIC = {"ifmif", "dones", "ifmif-dones", "ai", "llm", "lipac", "eveda"}

    def __init__(self, samples: list[dict], n: int = 5):
        self.n = n
        self.ngrams, self.entities = set(), set()
        for s in samples:
            for text in (s["question"], s["answer"]):
                words = re.findall(r"[a-z0-9]+", text.lower())
                self.ngrams |= {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}
            for tok in re.findall(r"\b[A-Za-z][A-Za-z0-9\-]*[A-Z0-9][A-Za-z0-9\-]*\b", s["question"]):
                if len(tok) >= 3 and tok.lower() not in self.GENERIC and (sum(c.isupper() for c in tok) >= 2 or any(c.isdigit() for c in tok)):
                    self.entities.add(tok.lower())

    def leaks(self, prompt: str) -> str | None:
        words = re.findall(r"[a-z0-9]+", prompt.lower())
        hit = next((g for g in (tuple(words[i:i + self.n]) for i in range(len(words) - self.n + 1)) if g in self.ngrams), None)
        if hit:
            return "quotes a sample: " + " ".join(hit)
        tokens = set(re.findall(r"[a-z0-9][a-z0-9\-]*", prompt.lower()))
        named = sorted(tokens & self.entities)
        return f"names sample-specific entities: {named}" if named else None


class Evolution:
    def __init__(self, args):
        self.args = args
        self.rng = random.Random(args.seed)
        self.out = ROOT / "results" / re.sub(r"[^\w.-]", "_", args.target)
        self.out.mkdir(parents=True, exist_ok=True)
        self.log = (self.out / "log.jsonl").open("a", encoding="utf-8")

        print("Loading paper DB into memory ...")
        self.db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
        self.harness = Harness(self.db, max_tokens=args.answer_tokens)
        self.prompt_db = PaperDB(PROMPT_CORPUS, in_memory=True) if PROMPT_CORPUS.exists() else None
        if self.prompt_db:
            self.prompt_db._model = self.db.model

        ops = [o for o in operators.OPERATORS if o != "research" or self.prompt_db]
        self.llm_arms = AdaptiveAllocator(args.optimisers, p_min=args.p_min, seed=args.seed)
        self.op_arms = AdaptiveAllocator(ops, p_min=args.p_min, seed=args.seed + 1)

        self.guard = None
        self._build_datasets()
        self.item_cache: dict[tuple, tuple] = {}
        self.model = args.proxy_target if args.proxy_target and args.proxy_gens > 0 else args.target

    # ---- data -------------------------------------------------------------------------

    def _add_docs(self, items):
        for item in items:
            for n, (title, text) in enumerate(item["docs"]):
                source = f"qa:{item['id']}:{n}"
                if not self.db.has_paper(source):
                    chunks = [{"kind": "text", "position": i, "text": t} for i, t in enumerate(chunk_text(text))]
                    self.db.add_paper(source, source, title, chunks, topic="qa-corpus")

    def _build_datasets(self):
        a = self.args
        if a.data == "samples":
            return self._build_sample_datasets()
        n_syn = a.dev // 2 + a.test // 2
        print(f"Preparing {n_syn} synthetic IFMIF-DONES QA pairs (cached in data/qa) ...")
        synthetic = load_synthetic(self.db, n_syn, generator=a.optimisers[0])
        self.rng.shuffle(synthetic)
        self.syn_dev, self.syn_test = synthetic[: a.dev // 2], synthetic[a.dev // 2:]
        self.rotation = [r for r in a.rotation if r in ROTATION]
        self.rotation_index = 0
        n_rot = a.dev - len(self.syn_dev)
        first = ROTATION[self.rotation[0]](n_rot + a.test - len(self.syn_test), seed=a.seed)
        self.rot_dev, self.rot_test = first[:n_rot], first[n_rot:]
        self._add_docs(self.rot_dev + self.rot_test)
        self.harness.reset_corpus()
        self.dev = self.syn_dev + self.rot_dev
        self.test = self.syn_test + self.rot_test
        print(f"Dev set: {len(self.syn_dev)} synthetic + {len(self.rot_dev)} {self.rotation[0]}; "
              f"test set: {len(self.test)} held out")

    def _build_sample_datasets(self):
        """Dev = style-matched synthetic QA from our own papers (half DONES, half AI papers), drawn from a
        larger pool; test = the organisers' sample questions, held out and only used at the very end."""
        a = self.args
        print(f"Preparing style-matched synthetic QA pools ({a.pool} per domain, cached in data/qa) ...")
        self.pools = build_style_pools(self.db, a.pool, a.generator)
        for pool in self.pools.values():
            self.rng.shuffle(pool)
        self.pool_cursor = 0
        self.dev = self._next_dev()
        self.test = load_challenge_samples()
        if self.args.test_limit:  # smoke tests only
            self.test = self.test[: self.args.test_limit]
        self.guard = LeakGuard(self.test)
        self.rotation = ["pool"]
        print(f"Dev set: {len(self.dev)} style-matched synthetic questions; test set: {len(self.test)} held-out "
              f"challenge samples (never shown to the optimisers); leak guard: {len(self.guard.entities)} entities")

    def _next_dev(self) -> list[dict]:
        half = self.args.dev // 2
        dev = []
        for pool in self.pools.values():
            start = (self.pool_cursor * half) % max(1, len(pool))
            dev += (pool[start:] + pool[:start])[:half]
        self.pool_cursor += 1
        return dev

    def rotate_corpus(self):
        """Stagnation: swap the public half of the dev set for another similar QA corpus."""
        if self.args.data == "samples":  # fresh questions from the style-matched pools
            self.dev = self._next_dev()
            print("  >> stagnation: dev set rotated to fresh style-matched questions")
            return "pool"
        self.rotation_index = (self.rotation_index + 1) % len(self.rotation)
        name = self.rotation[self.rotation_index]
        self.rot_dev = ROTATION[name](self.args.dev - len(self.syn_dev), seed=self.args.seed + self.rotation_index)
        self._add_docs(self.rot_dev)
        self.harness.reset_corpus()
        self.dev = self.syn_dev + self.rot_dev
        print(f"  >> stagnation: dev set rotated to {name}")
        return name

    # ---- fitness ----------------------------------------------------------------------

    def _run_item(self, model: str, prompt: str, item: dict):
        """One question under one prompt, cached per (model, prompt, question): racing and re-evaluation
        never repeat work."""
        key = (model, hashlib.sha1(prompt.encode()).hexdigest(), item["id"])
        if key not in self.item_cache:
            run = self.harness.run(model, prompt, item["question"])
            with self.harness.lock:  # the embedder is shared with the tools
                score = score_answers([run["scored_answer"]], [item["answer"]], self.db.embed)[0]
            self.item_cache[key] = (run, score)
        return self.item_cache[key]

    def _map(self, model: str, prompt: str, items: list[dict]):
        if self.args.workers > 1 and len(items) > 1:  # parallel requests to Ollama (OLLAMA_NUM_PARALLEL)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=self.args.workers) as pool:
                return list(pool.map(lambda it: self._run_item(model, prompt, it), items))
        return [self._run_item(model, prompt, it) for it in items]

    def evaluate(self, prompt: str, items: list[dict], model: str | None = None, race_against: dict | None = None) -> dict:
        """Mean answer score of `prompt` on `items`.

        Racing (successive halving): with `race_against` (the parent), the first `--race` questions are
        scored first and the child is abandoned if it trails the parent on those same questions by more
        than `--race-margin`; only promising children are scored on the rest.
        """
        model = model or self.model
        first, rest = (items[: self.args.race], items[self.args.race:]) if race_against else (items, [])
        done = self._map(model, prompt, first)
        raced_out = False
        if race_against and rest:
            partial = sum(s for _, s in done) / len(done)
            parent = [d["score"] for d in race_against["details"][: len(first)]]
            raced_out = partial < sum(parent) / len(parent) - self.args.race_margin
        if not raced_out:
            done += self._map(model, prompt, rest)
        runs, scores = [r for r, _ in done], [s for _, s in done]
        used = items[: len(done)]
        details = [{"question": i["question"], "gold": i["answer"], "pred": r["answer"], "trace": r["trace"],
                    "score": s} for i, r, s in zip(used, runs, scores)]
        return {"fitness": sum(scores) / len(scores) - prompt_length_penalty(prompt), "details": details,
                "raced_out": raced_out, "model": model,
                "tool_use": sum(r.get("self_directed", bool(r["trace"])) for r in runs) / len(runs),
                "cite_rate": sum(bool(r.get("cited")) for r in runs) / len(runs)}

    # ---- variation --------------------------------------------------------------------

    # GEPA-style Pareto selection: a candidate is on the front if it is (one of) the best on at least
    # one dev question; parents are sampled in proportion to how many questions they win. This keeps
    # "specialist" prompts that a mean-fitness tournament would throw away.

    @staticmethod
    def question_wins(population: list[dict], eps: float = 1e-6) -> dict[str, set[int]]:
        n_items = min(len(p["details"]) for p in population)
        wins = {p["id"]: set() for p in population}
        for j in range(n_items):
            best = max(p["details"][j]["score"] for p in population)
            if best <= 0:
                continue
            for p in population:
                if p["details"][j]["score"] >= best - eps:
                    wins[p["id"]].add(j)
        return wins

    def pareto_select(self, population: list[dict]) -> dict:
        wins = self.question_wins(population)
        front = [p for p in population if wins[p["id"]]]
        if not front:
            return max(population, key=lambda p: p["fitness"])
        return self.rng.choices(front, weights=[len(wins[p["id"]]) for p in front])[0]

    def complementary(self, parent: dict, population: list[dict]) -> dict:
        """Crossover partner that wins the questions the parent does not (GEPA's merge)."""
        wins = self.question_wins(population)
        others = [p for p in population if p["id"] != parent["id"]]
        if not others:
            return parent
        return max(others, key=lambda p: (len(wins[p["id"]] - wins[parent["id"]]), p["fitness"]))

    def survivors(self, candidates: list[dict], size: int) -> list[dict]:
        """Keep the Pareto front (most wins first), then fill up by mean fitness."""
        wins = self.question_wins(candidates)
        front = sorted((p for p in candidates if wins[p["id"]]),
                       key=lambda p: (len(wins[p["id"]]), p["fitness"]), reverse=True)
        best = max(candidates, key=lambda p: p["fitness"])
        keep = [best] + [p for p in front if p is not best]
        rest = sorted((p for p in candidates if p not in keep), key=lambda p: p["fitness"], reverse=True)
        return (keep + rest)[:size]

    def make_child(self, llm: str, op: str, population: list[dict]) -> tuple[str, list[dict]]:
        parent = self.pareto_select(population)
        parents = [parent]
        kwargs = {"rng": self.rng}
        if op == "crossover":
            other = self.complementary(parent, population)
            parents.append(other)
            kwargs["other"] = other["prompt"]
        elif op == "reflective":
            worst = sorted(parent["details"], key=lambda d: d["score"])[:3]
            kwargs["failures"] = worst
        elif op == "research":
            query = self.rng.choice([
                "automatic prompt optimization for small language models",
                "evolutionary prompt optimization mutation operators",
                "prompting for retrieval-augmented question answering",
                "tool use prompting ReAct agents", "chain-of-thought concise answers",
                "instruction following small models", "prompt compression", "self-verification prompting",
                "meta-prompting optimizer LLM", "domain-specific question answering prompts",
            ])
            hits = self.prompt_db.search(query, k=3, kind="text")
            kwargs["technique"] = self.rng.choice(hits)["text"] if hits else query
        child = getattr(operators, op)(llm, parent["prompt"], **kwargs)
        return child, parents

    # ---- main loop --------------------------------------------------------------------

    def individual(self, prompt: str, origin: str, parents=(), race_against: dict | None = None) -> dict:
        result = self.evaluate(prompt, self.dev, race_against=race_against)
        return {"prompt": prompt, "fitness": result["fitness"], "details": result["details"],
                "raced_out": result["raced_out"], "model": result["model"],
                "tool_use": result["tool_use"], "cite_rate": result.get("cite_rate", 0), "origin": origin,
                "parents": [p["id"] for p in parents], "id": hashlib.sha1(prompt.encode()).hexdigest()[:10]}

    def set_fidelity(self, model: str, population: list[dict]) -> list[dict]:
        """Multi-fidelity: switch the scoring model and re-score the population with it."""
        if model == self.model:
            return population
        print(f"\n  >> fidelity switch: scoring with {model} from now on (re-scoring the population)")
        self.model = model
        return sorted((self.individual(p["prompt"], p["origin"]) for p in population),
                      key=lambda p: p["fitness"], reverse=True)

    def write(self, event: dict):
        self.log.write(json.dumps(event) + "\n")
        self.log.flush()

    def run(self):
        a = self.args
        t0 = time.time()
        print(f"\n=== Evolving the base prompt for {a.target} | optimisers: {', '.join(a.optimisers)}")
        population = []
        seeds = list(dict.fromkeys(SEED_PROMPTS + previous_run_prompts(Path(a.seed_from)) if a.seed_from else SEED_PROMPTS))
        for n, prompt in enumerate(seeds):
            leak = self.guard.leaks(prompt) if self.guard else None
            if leak:
                print(f"  seed {n}: skipped by leak guard ({leak})")
                continue
            ind = self.individual(prompt, f"seed-{n}")
            population.append(ind)
            print(f"  seed {n}: fitness {ind['fitness']:.4f}  self-directed tool use {ind['tool_use']:.0%}  "
                  f"cites {ind.get('cite_rate', 0):.0%}")
        per_gen = (time.time() - t0) / max(1, len(population))
        print(f"  (~{per_gen:.0f}s per prompt evaluation on {len(self.dev)} questions)")
        while len(population) < a.pop:
            llm = self.llm_arms.choose()
            child = operators.ballistic(llm, self.rng.choice(SEED_PROMPTS), self.rng)
            ind = self.individual(operators.repair(llm, child), f"init:{llm}")
            population.append(ind)
            print(f"  init ({llm}): fitness {ind['fitness']:.4f}")

        best = max(population, key=lambda p: p["fitness"])
        stale = 0
        for gen in range(1, a.gens + 1):
            g0 = time.time()
            if a.proxy_target and gen == a.proxy_gens + 1:  # multi-fidelity: final generations on the real target
                population = self.set_fidelity(a.target, population)
                best = population[0]
            plan = sorted(self.llm_arms.allocate(a.children))  # grouped by LLM: fewer model swaps in Ollama
            print(f"\n--- generation {gen}/{a.gens}  best {best['fitness']:.4f}  scoring with {self.model}  "
                  f"LLM slots: { {m: plan.count(m) for m in a.optimisers} }")

            # Phase A (optimiser LLMs): create every child of this generation first ...
            candidates = []
            for llm in plan:
                op = self.op_arms.choose()
                try:
                    raw, parents = self.make_child(llm, op, population)
                    candidates.append((llm, op, raw, parents))
                except Exception as e:
                    print(f"  {llm}/{op}: operator failed ({e})")
                    self.llm_arms.record(llm, 0.0)
                    self.op_arms.record(op, 0.0)
            repairer = self.llm_arms.best_arm()  # best-credited LLM repairs, all in one batch
            prepared = []
            for llm, op, raw, parents in candidates:
                try:
                    prompt = operators.repair(repairer, raw)
                except Exception as e:
                    print(f"  {llm}/{op}: repair failed ({e})")
                    self.llm_arms.record(llm, 0.0)
                    self.op_arms.record(op, 0.0)
                    continue
                leak = self.guard.leaks(prompt) if self.guard else None
                if leak:
                    print(f"  {llm}/{op}: child rejected by leak guard ({leak})")
                    self.llm_arms.record(llm, 0.0)
                    self.op_arms.record(op, 0.0)
                    continue
                if any(prompt == p["prompt"] for p in population) or any(prompt == c[2] for c in prepared):
                    continue
                prepared.append((llm, op, prompt, parents))

            # ... Phase B (target model): then score them all, racing each child against its best parent.
            children = []
            for llm, op, prompt, parents in prepared:
                best_parent = max(parents, key=lambda p: p["fitness"])
                ind = self.individual(prompt, f"{op}:{llm}", parents, race_against=best_parent)
                parent_fit = best_parent["fitness"]
                reward = 0.0 if ind["raced_out"] else max(0.0, (ind["fitness"] - parent_fit) / max(parent_fit, 1e-6))
                self.llm_arms.record(llm, reward)
                self.op_arms.record(op, reward)
                if ind["raced_out"]:
                    print(f"  {llm:12s} {op:10s} -> raced out after {len(ind['details'])} questions "
                          f"({ind['fitness']:.4f} vs parent)")
                    continue
                children.append(ind)
                mark = "  ** improved on parent" if reward > 0 else ""
                print(f"  {llm:12s} {op:10s} -> {ind['fitness']:.4f} (parent {parent_fit:.4f}){mark}")

            population = self.survivors(population + children, a.pop)
            improved = population[0]["fitness"] > best["fitness"] + 1e-6
            self.llm_arms.end_generation(improved)
            self.op_arms.end_generation(improved)
            if improved:
                best, stale = population[0], 0
            else:
                stale += 1
            rotated = None
            if stale >= a.patience and len(self.rotation) > 1:
                rotated = self.rotate_corpus()
                population = sorted((self.individual(p["prompt"], p["origin"]) for p in population),
                                    key=lambda p: p["fitness"], reverse=True)
                best, stale = population[0], 0

            self.write({"gen": gen, "best": best["fitness"], "best_id": best["id"], "rotated": rotated,
                        "llms": self.llm_arms.report(), "operators": self.op_arms.report(),
                        "population": [{k: p[k] for k in ("id", "fitness", "origin", "parents", "tool_use", "prompt")}
                                       for p in population], "seconds": round(time.time() - g0)})
            (self.out / "best_prompt.txt").write_text(best["prompt"], encoding="utf-8")
            print(f"  best {best['fitness']:.4f} ({best['origin']})  LLM credit: "
                  + ", ".join(f"{m} p={r['p']}" for m, r in self.llm_arms.report().items()))

        self.final_report(best)

    def final_report(self, best: dict):
        print("\n=== Held-out test set")
        print(f"  (scored with {self.args.target})")
        baseline = self.evaluate(SEED_PROMPTS[0], self.test, model=self.args.target)
        evolved = self.evaluate(best["prompt"], self.test, model=self.args.target)
        summary = {"target": self.args.target, "test_baseline": baseline["fitness"],
                   "test_evolved": evolved["fitness"], "best_prompt": best["prompt"],
                   "llm_credit": self.llm_arms.report(), "operator_credit": self.op_arms.report()}
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"  baseline prompt: {baseline['fitness']:.4f}\n  evolved prompt:  {evolved['fitness']:.4f}")
        # Long-form test answers are slow on CPU: compare with the baseline only (the current file prompt
        # is one of the seeds, so evolution already had to beat it on the dev set).
        if self.args.write_submission and evolved["fitness"] > baseline["fitness"]:
            SUBMISSION_PROMPT.write_text(best["prompt"], encoding="utf-8")
            print(f"  -> wrote the evolved prompt to {SUBMISSION_PROMPT}")
        print(f"\nBest prompt saved to {self.out / 'best_prompt.txt'}:\n\n{best['prompt']}")


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", default="qwen2.5:1.5b", help="Ollama model whose base prompt is evolved")
    parser.add_argument("--optimisers", default="qwen2.5:3b,phi4-mini,gemma3:4b,llama3.2:3b",
                        help="comma-separated local Ollama models that run the genetic operators")
    parser.add_argument("--pop", type=int, default=6, help="population size (mu)")
    parser.add_argument("--children", type=int, default=6, help="offspring per generation (lambda)")
    parser.add_argument("--gens", type=int, default=8)
    parser.add_argument("--dev", type=int, default=12, help="dev questions per fitness evaluation")
    parser.add_argument("--test", type=int, default=20, help="held-out test questions")
    parser.add_argument("--patience", type=int, default=2, help="stale generations before rotating the QA corpus")
    parser.add_argument("--rotation", default="qasper,sciq,pubmedqa", help="public QA corpora to rotate through")
    parser.add_argument("--p-min", type=float, default=0.1, help="minimum share of slots per LLM/operator")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data", choices=["samples", "legacy"], default="samples",
                        help="samples: style-matched dev + challenge samples as held-out test")
    parser.add_argument("--pool", type=int, default=16, help="synthetic questions per domain (samples mode)")
    parser.add_argument("--generator", default="gemma3:4b", help="local model that writes the synthetic QA")
    parser.add_argument("--answer-tokens", type=int, default=350, help="max tokens per answer during evolution")
    parser.add_argument("--workers", type=int, default=1, help="parallel questions (needs OLLAMA_NUM_PARALLEL >= workers)")
    parser.add_argument("--race", type=int, default=2, help="questions scored before a child may be raced out")
    parser.add_argument("--race-margin", type=float, default=0.05, help="how far behind its parent a child may be")
    parser.add_argument("--proxy-target", default="", help="faster model used to score the early generations")
    parser.add_argument("--proxy-gens", type=int, default=0, help="generations scored with --proxy-target")
    parser.add_argument("--test-limit", type=int, default=0, help="use only the first N test questions (smoke tests)")
    parser.add_argument("--seed-from", default="", help="log.jsonl of an earlier run whose top prompts become seeds")
    parser.add_argument("--no-write-submission", dest="write_submission", action="store_false",
                        help="don't update submission/system_prompt.txt even if the evolved prompt wins")
    args = parser.parse_args()
    args.optimisers = [m.strip() for m in args.optimisers.split(",") if m.strip()]
    args.rotation = [r.strip() for r in args.rotation.split(",") if r.strip()]
    Evolution(args).run()


if __name__ == "__main__":
    main()
