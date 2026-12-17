"""Which tools, and how many calls, retrieve the evidence best for each question type?

    .venv\\Scripts\\python.exe -m optimizer.strategy_study

Retrieval-level study (no LLM in the loop, so many strategies can be compared cheaply):
  * questions: the style-matched synthetic pools (true question types; gold = the passage each question
    was written from) + QASPER questions with annotated evidence (types from the rule-based classifier).
    The challenge samples are NOT used: they are the held-out test.
  * strategies: deterministic simulations of tool sequences (1-3 calls) with automatic arguments,
    e.g. GREP of the question's rarest term, SEARCH_TAG with the best-matching tag.
  * metrics: passage hit (a gold passage is among the returned ones), document hit (a returned passage
    comes from the gold document, so READ could reach the answer), and evidence cost (passages returned).
Writes submission/routing.json: question-type classifier rules + the best strategy per type.
"""

import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from submission.agent_tools import Toolbox
from submission.paperdb import DEFAULT_DB_PATH, PaperDB, chunk_text
from submission.rl_search import _tok
from submission.tagging import STOPWORDS, TAXONOMY

ROOT = Path(__file__).resolve().parent.parent
ROUTING_PATH = ROOT / "submission" / "routing.json"

# ---- question-type classifier (rule-based, transparent; accuracy is measured below) -----------

TYPE_RULES = [
    ("comparative", r"\b(compare|compared|comparing|comparison|differ|difference|differences|versus|vs\.?|"
                    r"contrast|rather than|whereas)\b"),
    ("procedural", r"\b(calculate|compute|estimate|how many|how much|what would be the|round(ed|ing)?|"
                   r"derive|formula|equation|ratio|rate of|volume|decay constant|define it mathematically)\b"),
    ("causal", r"\b(why|how (do|does|did|is|are|can)|reason|cause[sd]?|purpose|role of|explain|mechanism|"
               r"lead to|result in)\b"),
    ("predictive", r"\b(if|would|predict|expected|what happens|appropriate|suppose|in the case|could)\b"),
]


def classify(question: str) -> str:
    q = question.lower()
    for qtype, pattern in TYPE_RULES:
        if re.search(pattern, q):
            return qtype
    return "factual"


# ---- data --------------------------------------------------------------------------------------

def _norm(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def load_pools(db) -> list[dict]:
    rows = {}
    for (cid,) in db.conn.execute("SELECT id FROM chunks"):
        rows[cid] = True
    out = []
    for path in (ROOT / "data" / "qa").glob("synthetic-v2-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            item = json.loads(line)
            chunk = db.get_chunk(int(item["chunk_id"]))
            if chunk:
                out.append({"question": item["question"], "type": item["question_type"], "domain": path.stem[13:],
                            "gold_chunks": {int(item["chunk_id"])}, "gold_papers": {chunk["paper_id"]}})
    return out


def load_qasper(db, n_papers: int, seed: int) -> list[dict]:
    import pandas as pd
    from huggingface_hub import hf_hub_download
    df = pd.read_parquet(hf_hub_download("allenai/qasper", "qasper/test/0000.parquet", repo_type="dataset",
                                         revision="refs/convert/parquet")).sample(frac=1, random_state=seed)
    out = []
    for _, row in df.head(n_papers).iterrows():
        sections = row["full_text"]
        text = "\n\n".join(f"{n}\n" + "\n".join(p) for n, p in zip(sections["section_name"], sections["paragraphs"]))
        source = f"qasper-test:{row['id']}"
        pid = db.add_paper(source, source, row["title"],
                           [{"kind": "text", "position": i, "text": t} for i, t in enumerate(chunk_text(text))],
                           topic="qasper-test")
        chunks = db.conn.execute("SELECT id, text_z FROM chunks WHERE paper_id = ?", (pid,)).fetchall()
        texts = {cid: _norm(__import__("zlib").decompress(z).decode("utf-8")) for cid, z in chunks}
        for question, answers in zip(row["qas"]["question"], row["qas"]["answers"]):
            evidence = [e for a in answers["answer"] for e in a["evidence"] if len(e) > 80 and "FLOAT" not in e]
            snippets = [_norm(e)[20:100] for e in evidence[:3]]
            gold = {cid for cid, t in texts.items() for s in snippets if s in t}
            if gold:
                q = f'In the paper "{row["title"]}": {question}'
                out.append({"question": q, "type": classify(q), "domain": "qasper",
                            "gold_chunks": gold, "gold_papers": {pid}})
    return out


# ---- strategy primitives: each returns ranked (chunk_id, paper_id) lists -------------------------

class Primitives:
    def __init__(self, db, toolbox: Toolbox):
        self.db, self.tb = db, toolbox
        ids, kinds, paper_ids, matrix = db._load_index()
        text = kinds == "text"
        self.ids, self.papers, self.matrix = ids[text], paper_ids[text], matrix[text]
        rows = dict(db.conn.execute("SELECT id, text_z FROM chunks WHERE kind = 'text'").fetchall())
        import zlib
        self.lower = [zlib.decompress(rows[int(i)]).decode("utf-8").lower() for i in self.ids]
        df = defaultdict(int)
        for t in self.lower:
            for w in set(_tok(t)):
                df[w] += 1
        n = len(self.lower)
        self.idf = {w: np.log((n + 1) / (c + 0.5)) for w, c in df.items()}
        self.tag_map = db.tag_map()
        self.tag_names = [t for t in TAXONOMY if t in self.tag_map]
        self.tag_vecs = db.embed([f"{t}: {TAXONOMY[t]}" for t in self.tag_names])
        self._qvec = {}

    def qvec(self, q):
        if q not in self._qvec:
            self._qvec[q] = self.db.embed([q])[0]
        return self._qvec[q]

    def _pack(self, rows, k):
        return [(int(self.ids[r]), int(self.papers[r])) for r in rows[:k]]

    def key_terms(self, q, n=3):
        words = [w for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|\d+(?:\.\d+)?", q)
                 if w.lower() not in STOPWORDS and len(w) > 2]
        words = list(dict.fromkeys(words))
        return sorted(words, key=lambda w: -self.idf.get(w.lower(), 0))[:n]

    def hybrid(self, q, k=3, expand=False):
        query = self.tb.expand_query(q) if expand else q
        return [(h["id"], h["paper_id"]) for h in self.db.search(query, k=k, kind="text")]

    def deep(self, q, k=4):
        hits, _ = self.tb._deep(q, k)
        return [(h["id"], h["paper_id"]) for h in hits]

    def grep(self, q, k=5):
        terms = self.key_terms(q, 1)
        if not terms:
            return []
        t = terms[0].lower()
        hit = np.array([t in x for x in self.lower])
        scores = np.where(hit, self.matrix @ self.qvec(q), -np.inf)
        rows = [r for r in np.argsort(-scores)[:k] if np.isfinite(scores[r])]
        return self._pack(rows, k)

    def grep_all(self, q, k=5):
        terms = [t.lower() for t in self.key_terms(q, 3)]
        if len(terms) < 2:
            return self.grep(q, k)
        docs = None
        for t in terms:
            with_t = {int(p) for p, x in zip(self.papers, self.lower) if t in x}
            docs = with_t if docs is None else docs & with_t
        allowed = np.isin(self.papers, list(docs or []))
        scores = np.where(allowed, self.matrix @ self.qvec(q), -np.inf)
        rows = [r for r in np.argsort(-scores)[:k] if np.isfinite(scores[r])]
        return self._pack(rows, k)

    def tag(self, q, k=3):
        best = self.tag_names[int(np.argmax(self.tag_vecs @ self.qvec(q)))]
        return [(h["id"], h["paper_id"]) for h in self.db.search(q, k=k, kind="text", paper_ids=self.tag_map[best])]


PRIMITIVES = {
    "CONTEXT(4)": lambda p, q: p.hybrid(q, 4),
    "SEARCH": lambda p, q: p.hybrid(q, 3, expand=True),
    "SEARCH-noexpand": lambda p, q: p.hybrid(q, 3, expand=False),
    "DEEP_SEARCH": lambda p, q: p.deep(q, 4),
    "GREP": lambda p, q: p.grep(q),
    "GREP_ALL": lambda p, q: p.grep_all(q),
    "SEARCH_TAG": lambda p, q: p.tag(q),
}
SINGLE = list(PRIMITIVES)
COMBOS = [("CONTEXT(4)", x) for x in ("DEEP_SEARCH", "SEARCH", "GREP", "GREP_ALL", "SEARCH_TAG")] + \
         [("CONTEXT(4)",) + c for c in combinations(("DEEP_SEARCH", "SEARCH", "GREP", "GREP_ALL"), 2)]


_memo: dict = {}


def run_strategy(p, steps, q):
    seen, out = set(), []
    for step in steps:
        if (step, q) not in _memo:  # each tool runs once per question, shared by all combinations
            _memo[(step, q)] = PRIMITIVES[step](p, q)
        for cid, pid in _memo[(step, q)]:
            if cid not in seen:
                seen.add(cid)
                out.append((cid, pid))
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    random.seed(0)
    db = PaperDB(DEFAULT_DB_PATH, in_memory=True)
    pools = load_pools(db)
    print(f"style-matched questions: {len(pools)}")
    qasper = load_qasper(db, 40, 0)
    print(f"QASPER questions with evidence: {len(qasper)}")
    tb = Toolbox([db])  # built after the QASPER papers were added
    from submission.rl_search import RLSearcher
    rl = RLSearcher([db])
    tb._deep = lambda q, k: rl.search(q, k)
    prim = Primitives(db, tb)

    # classifier accuracy on the questions whose type is known
    correct = sum(classify(x["question"]) == x["type"] for x in pools if x["type"] != "false-premise")
    known = sum(x["type"] != "false-premise" for x in pools)
    print(f"rule-based type classifier accuracy on style-matched questions: {correct}/{known}")

    questions = pools + qasper
    strategies = [(s,) for s in SINGLE] + COMBOS
    table = defaultdict(lambda: defaultdict(list))  # type -> strategy -> [(passage hit, doc hit, cost)]
    for x in questions:
        for steps in strategies:
            got = run_strategy(prim, steps, x["question"])
            passage = any(cid in x["gold_chunks"] for cid, _ in got)
            doc = any(pid in x["gold_papers"] for _, pid in got)
            for group in (x["type"], "ALL"):
                table[group][" + ".join(steps)].append((passage, doc, len(got)))

    routing = {"classifier": TYPE_RULES, "best": {}, "results": {}}
    for group in sorted(table, key=lambda g: (g == "ALL", g)):
        rows = table[group]
        n = len(next(iter(rows.values())))
        print(f"\n=== {group} (n={n})   passage-hit  doc-hit  passages")
        ranked = sorted(rows.items(), key=lambda kv: (-np.mean([r[0] for r in kv[1]]) - 0.5 * np.mean([r[1] for r in kv[1]]),
                                                      np.mean([r[2] for r in kv[1]])))
        for name, rs in ranked[:8]:
            print(f"  {name:42s} {np.mean([r[0] for r in rs]):6.2f}  {np.mean([r[1] for r in rs]):6.2f}  {np.mean([r[2] for r in rs]):5.1f}")
        best_name, best_rs = ranked[0]
        routing["best"][group] = {"strategy": best_name.split(" + "), "n": n,
                                  "passage_hit": round(float(np.mean([r[0] for r in best_rs])), 3),
                                  "doc_hit": round(float(np.mean([r[1] for r in best_rs])), 3)}
        routing["results"][group] = {k: [round(float(np.mean([r[i] for r in v])), 3) for i in range(3)]
                                     for k, v in rows.items()}
    ROUTING_PATH.write_text(json.dumps(routing, indent=2), encoding="utf-8")
    print(f"\nrouting table -> {ROUTING_PATH}")


if __name__ == "__main__":
    main()
