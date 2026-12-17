"""Train the DEEP_SEARCH policy (submission/rl_search.py) with REINFORCE.

    .venv\\Scripts\\python.exe -m optimizer.train_search_rl --iterations 150

Training questions (no LLM needed):
  * inverse-cloze pseudo-queries from the paper DB: a sentence with words dropped, or a question built
    from a passage's rarest terms; gold = the passage they came from
  * QASPER (train split) questions with their annotated evidence paragraphs as gold; the papers are
    added to an in-memory copy of the DB, so the paper DB acts as distractors
  * cached synthetic IFMIF-DONES QA (data/qa/), whose gold passage is known
Reward = 1/rank of a gold passage in the returned top-5 minus a cost per search step. The policy is
compared on held-out questions against fixed strategies, and saved only if it beats the best of them.
"""

import argparse
import json
import random
import re
import sys
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch

from submission.paperdb import DEFAULT_DB_PATH, PaperDB, chunk_text
from submission.reranker import CONFIG_PATH, available as rerank_available
from submission.rl_search import (ACTIONS, MAX_STEPS, POLICY_PATH, STEP_COST, TOP_K, Policy, SearchEnv, _fuse,
                                  rerank_rows, run_episode, state_dim)
from submission.tagging import STOPWORDS, Tagger

ROOT = Path(__file__).resolve().parent.parent


def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


# ---- training questions ------------------------------------------------------------------

def ict_questions(env: SearchEnv, n: int, rng: random.Random) -> list[dict]:
    """Inverse cloze task: questions derived from a passage, whose gold answer is that passage."""
    out, rows = [], [r for r, t in enumerate(env.texts) if len(t) > 500]
    wh = ["What", "Which", "How", "What is known about"]
    while len(out) < n and rows:
        row = rng.choice(rows)
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", env.texts[row]) if 10 <= len(s.split()) <= 45]
        if not sentences:
            continue
        sentence = rng.choice(sentences)
        words = sentence.split()
        if rng.random() < 0.5:  # noisy sentence: drop ~35% of the words
            query = " ".join(w for w in words if rng.random() > 0.35)
        else:                   # keyword question from the rarest words of the passage
            vocab = {w.strip(".,;:()").lower(): w.strip(".,;:()") for w in env.texts[row].split()}
            rare = sorted((w for w in vocab if w.isalpha() and w not in STOPWORDS and len(w) > 3),
                          key=lambda w: -env.idf.get(w, 0))[:rng.randint(3, 6)]
            query = f"{rng.choice(wh)} {' '.join(vocab[w] for w in rare)}?"
        out.append({"question": query, "gold": {row}, "source": "ict"})
    return out


def add_qasper(db: PaperDB, n_papers: int, seed: int) -> list[dict]:
    """Add QASPER train papers to the (in-memory) DB; return questions with gold evidence snippets."""
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("allenai/qasper", "qasper/train/0000.parquet", repo_type="dataset",
                                         revision="refs/convert/parquet")).sample(frac=1, random_state=seed)
    questions = []
    for _, row in df.head(n_papers).iterrows():
        sections = row["full_text"]
        text = "\n\n".join(f"{name}\n" + "\n".join(paras)
                           for name, paras in zip(sections["section_name"], sections["paragraphs"]))
        source = f"qasper-train:{row['id']}"
        chunks = [{"kind": "text", "position": i, "text": t} for i, t in enumerate(chunk_text(text))]
        db.add_paper(source, source, row["title"], chunks, topic="qasper-train",
                     abstract=row["abstract"])
        for question, answers in zip(row["qas"]["question"], row["qas"]["answers"]):
            evidence = [e for a in answers["answer"] for e in a["evidence"] if len(e) > 80 and "FLOAT SELECTED" not in e]
            if evidence:
                questions.append({"question": f'In the paper "{row["title"]}": {question}',
                                  "snippets": [_norm(e)[20:100] for e in evidence[:3]], "source": "qasper"})
    return questions


def resolve_gold(env: SearchEnv, questions: list[dict]) -> list[dict]:
    resolved = []
    for q in questions:
        if "gold" in q:
            resolved.append(q)
            continue
        gold = {r for s in q["snippets"] for r, t in enumerate(env.texts) if s in t}
        if gold:
            resolved.append({**q, "gold": gold})
    return resolved


def synthetic_questions(env: SearchEnv) -> list[dict]:
    out = []
    for path in (ROOT / "data" / "qa").glob("synthetic-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            row = env.row_of_chunk.get(int(item.get("chunk_id", -1)))
            if row is not None:
                out.append({"question": item["question"], "gold": {row}, "source": "synthetic"})
    return out


# ---- evaluation --------------------------------------------------------------------------

def reciprocal_rank(rows, gold) -> float:
    return next((1 / r for r, row in enumerate(rows[:TOP_K], 1) if int(row) in gold), 0.0)


def fixed_strategies(env: SearchEnv):
    def dense(q):
        return env.dense(env.embed(q))[:TOP_K]

    def hybrid(q):
        return _fuse([env.dense(env.embed(q)), env.bm25(q)])[:TOP_K]

    def hybrid_grep(q):  # a hand-written DCI-style strategy: dense + bm25 + grep of the rarest term
        qvec = env.embed(q)
        terms = env.candidate_terms(q)
        best = max(terms, key=lambda t: env.term_features(t)[0]) if terms else ""
        return _fuse([env.dense(qvec), env.bm25(q), env.grep_terms([best], qvec)])[:TOP_K]

    strategies = {"dense": dense, "hybrid (current)": hybrid, "hybrid+grep": hybrid_grep}
    if rerank_available():
        def hybrid_rerank(q):
            return rerank_rows(env, q, _fuse([env.dense(env.embed(q)), env.bm25(q)])[:20])
        strategies["hybrid+rerank"] = hybrid_rerank
    return strategies


def evaluate(env, policy, questions, with_rerank: bool = True) -> dict:
    results = {}
    for name, fn in fixed_strategies(env).items():
        rr = [reciprocal_rank(fn(q["question"]), q["gold"]) for q in questions]
        results[name] = (float(np.mean([r > 0 for r in rr])), float(np.mean(rr)), 0.0)
    rr, steps = [], []
    for q in questions:
        rows, taken = run_episode(env, policy, q["question"])
        rr.append(reciprocal_rank(rows, q["gold"]))
        steps.append(len(taken))
    results["RL policy"] = (float(np.mean([r > 0 for r in rr])), float(np.mean(rr)), float(np.mean(steps)))
    if rerank_available() and with_rerank:
        rr = [reciprocal_rank(rerank_rows(env, q["question"], run_episode(env, policy, q["question"], top_k=20)[0]),
                              q["gold"]) for q in questions]
        results["RL+rerank"] = (float(np.mean([r > 0 for r in rr])), float(np.mean(rr)), float(np.mean(steps)))
    return results


def evaluate_by_source(env, policy, questions) -> dict:
    """Evaluate each question source separately and return the macro-average.

    Pseudo-queries (ICT) share many exact words with their passage, which favours BM25; real questions
    (QASPER, synthetic domain QA) do not. Averaging over sources keeps the decision honest.
    """
    per_source = {}
    for source in sorted({q["source"] for q in questions}):
        subset = [q for q in questions if q["source"] == source]
        if len(subset) >= 5:
            per_source[source] = evaluate(env, policy, subset)
            print_eval(per_source[source], f"held-out [{source}, n={len(subset)}]")
    # Decide on real questions only: pseudo-queries copy words from their passage and reward keyword
    # matching far more than real questions do (measured: RL wins on ICT but loses on QASPER).
    real = {s: r for s, r in per_source.items() if s != "ict"} or per_source
    names = list(next(iter(real.values())))
    macro = {n: tuple(float(np.mean([r[n][i] for r in real.values()])) for i in range(3)) for n in names}
    print_eval(macro, f"DECISION: average over real-question sources ({', '.join(real)})")
    return macro


def print_eval(results: dict, label: str):
    print(f"\n{label}:  {'strategy':18s} recall@5   MRR@5   steps")
    for name, (recall, mrr, steps) in results.items():
        print(f"{'':{len(label) + 3}}{name:18s} {recall:7.3f}  {mrr:7.3f}   {steps:4.1f}")


# ---- REINFORCE -----------------------------------------------------------------------------

def train(env, policy: Policy, questions, iterations: int, batch: int, lr: float, entropy: float, seed: int):
    rng = np.random.default_rng(seed)
    params = {k: torch.tensor(v, requires_grad=True) for k, v in policy.p.items()}
    opt = torch.optim.Adam(params.values(), lr=lr)
    baseline = 0.0
    for it in range(1, iterations + 1):
        policy.p = {k: v.detach().numpy().copy() for k, v in params.items()}
        episodes = []
        for q in rng.choice(len(questions), size=batch, replace=False):
            record = []
            rows, taken = run_episode(env, policy, questions[q]["question"], rng=rng, greedy=False, record=record)
            reward = reciprocal_rank(rows, questions[q]["gold"]) - STEP_COST * len(taken)
            episodes.append((record, reward))
        rewards = np.array([r for _, r in episodes])
        baseline = 0.9 * baseline + 0.1 * rewards.mean() if it > 1 else rewards.mean()
        loss = torch.zeros(())
        for record, reward in episodes:
            advantage = float(reward - baseline)
            for state, mask, action, tfeat, chosen in record:
                h = torch.tanh(torch.tensor(state) @ params["W1"] + params["b1"])
                logits = h @ params["W2"] + params["b2"]
                logits = logits.masked_fill(~torch.tensor(mask), -1e9)
                logp = torch.log_softmax(logits, -1)
                loss = loss - advantage * logp[action] + entropy * (logp.exp() * logp).sum()
                if chosen:  # key-term choices (sampled without replacement)
                    ts = torch.tensor(tfeat) @ params["wt"]
                    remaining = list(range(len(tfeat)))
                    for c in chosen:
                        loss = loss - advantage * torch.log_softmax(ts[remaining], -1)[remaining.index(c)]
                        remaining.remove(c)
        opt.zero_grad()
        (loss / batch).backward()
        opt.step()
        if it % 10 == 0 or it == 1:
            print(f"  iter {it:4d}  mean reward {rewards.mean():+.3f}  baseline {baseline:+.3f}")
    policy.p = {k: v.detach().numpy().copy() for k, v in params.items()}
    return policy


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=150)
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--entropy", type=float, default=0.01)
    parser.add_argument("--ict", type=int, default=600, help="inverse-cloze questions")
    parser.add_argument("--qasper-papers", type=int, default=250)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-only", action="store_true",
                        help="re-evaluate the saved policy (same held-out split) and re-decide the retrieval config")
    args = parser.parse_args()
    random.seed(args.seed)
    t0 = time.time()

    print("Loading DB and adding QASPER train papers as extra documents/distractors ...")
    db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
    qasper = add_qasper(db, args.qasper_papers, args.seed)
    Tagger(db).tag_all()  # tag the added papers too (in memory only)
    env = SearchEnv(db)
    questions = ict_questions(env, args.ict, random.Random(args.seed)) + resolve_gold(env, qasper)
    random.Random(args.seed).shuffle(questions)
    split = int(len(questions) * 0.85)
    train_q, test_q = questions[:split], questions[split:]
    synthetic = synthetic_questions(env)  # never trained on: held out, closest to the challenge domain
    test_q += synthetic
    questions += synthetic
    counts = ", ".join(f"{s}: {sum(q['source'] == s for q in questions)}" for s in ("ict", "qasper", "synthetic"))
    print(f"{len(env.texts)} chunks; {len(train_q)} training / {len(test_q)} held-out questions ({counts}); "
          f"setup {time.time() - t0:.0f}s")

    if args.eval_only:
        if not POLICY_PATH.exists():
            sys.exit(f"--eval-only needs a saved policy at {POLICY_PATH}")
        policy = Policy.load(POLICY_PATH)
    else:
        policy = Policy(state_dim=state_dim(env.matrix.shape[1]), seed=args.seed)
        print_eval(evaluate(env, policy, test_q, with_rerank=False), "before training (all held-out)")
        t1 = time.time()
        train(env, policy, train_q, args.iterations, args.batch, args.lr, args.entropy, args.seed)
        print(f"training took {time.time() - t1:.0f}s")
    results = evaluate_by_source(env, policy, test_q)

    # Data-driven retrieval config used by the submission and the DEEP_SEARCH tool.
    config = {
        "rerank_preretrieval": "hybrid+rerank" in results and results["hybrid+rerank"][1] > results["hybrid (current)"][1],
        "rerank_deep_search": "RL+rerank" in results and results["RL+rerank"][1] > results["RL policy"][1],
        "heldout_mrr": {k: round(v[1], 4) for k, v in results.items()},
    }
    CONFIG_PATH.write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"\nretrieval config -> {CONFIG_PATH}: {config}")

    best_fixed = max(v[1] for k, v in results.items() if k not in ("RL policy", "RL+rerank"))
    if max(results["RL policy"][1], results.get("RL+rerank", (0, 0))[1]) >= best_fixed:
        policy.save()
        size = POLICY_PATH.stat().st_size / 1024
        print(f"\nRL policy beats the best fixed strategy on MRR@5; saved to {POLICY_PATH} ({size:.0f} KB)")
    else:
        print(f"\nRL policy did not beat the best fixed strategy (MRR {results['RL policy'][1]:.3f} < {best_fixed:.3f}); "
              "not used. DEEP_SEARCH falls back to dense+bm25.")
        if POLICY_PATH.exists():  # keep it for reference, but out of the submission
            rejected = POLICY_PATH.parent.parent / "results" / "rl_search_policy_rejected.npz"
            rejected.parent.mkdir(exist_ok=True)
            POLICY_PATH.replace(rejected)
            print(f"moved the previously saved policy to {rejected}")
    actions = Policy.load(POLICY_PATH) if POLICY_PATH.exists() else policy
    usage = {a: 0 for a in ACTIONS}
    for q in test_q[:100]:
        for name in run_episode(env, actions, q["question"])[1]:
            usage[name.split("(")[0]] += 1
    print("action usage on held-out questions:", usage)


if __name__ == "__main__":
    main()
