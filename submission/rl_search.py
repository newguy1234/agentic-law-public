"""RL-trained search policy over a PaperDB, exposed to the LLM as the DEEP_SEARCH tool.

An adaptive-retrieval agent in the spirit of Adaptive-RAG / Search-R1, but small enough to train on a
CPU and ship offline: instead of training LLM weights, a tiny policy learns *how to search*:
which retrieval action to take next, which question terms to grep for, and when to stop.

Episode: start from an empty candidate pool; each step the policy picks one action, whose ranked
chunks are fused into the pool (reciprocal rank fusion); "stop" ends the episode and the pool's top-k
passages are returned. Reward (training only) = 1/rank of the gold evidence in the top-k, minus a
small cost per step, so the policy learns to search more only when it pays off.

Actions
  dense      embedding similarity over all chunks
  bm25       keyword ranking
  grep_key   chunks containing the policy's best key term (exact match), ranked by similarity
  grep_all   chunks / papers containing all of the top 2-3 key terms (combining weak clues, as in DCI)
  tag        similarity search inside the topic tag closest to the question
  doc_first  coarse-to-fine: top papers by paper vector, then chunks within them (RAPTOR-lite)
  expand     pseudo-relevance feedback: add salient terms from the current best chunk, re-search
  stop       return the pool

Inference is numpy only; the policy file (rl_search_policy.npz) is well under 1 MB.
"""

import math
import re
from collections import Counter
from pathlib import Path

import numpy as np

try:
    from tagging import STOPWORDS, TAXONOMY
except ImportError:
    from submission.tagging import STOPWORDS, TAXONOMY

ACTIONS = ["dense", "bm25", "grep_key", "grep_all", "tag", "doc_first", "expand", "stop"]
MAX_STEPS = 4
POOL_DEPTH = 20
TOP_K = 5
STEP_COST = 0.02
POLICY_PATH = Path(__file__).resolve().parent / "rl_search_policy.npz"
_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-\.]*[A-Za-z0-9]|\d+(?:\.\d+)?")
N_TERM_FEATURES = 8


def _tok(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


class SearchEnv:
    """Retrieval primitives + feature extraction over one PaperDB (text chunks only)."""

    def __init__(self, db):
        self.db = db
        ids, kinds, paper_ids, matrix = db._load_index()
        text = kinds == "text"
        self.all_chunk_ids, self.all_paper_ids = ids, paper_ids
        self.chunk_ids, self.paper_ids = ids[text], paper_ids[text]
        self.text_rows, self.matrix = np.flatnonzero(text), matrix  # retain the shared matrix; boolean indexing copies it
        self.bm25_mask = text
        # PaperDB already builds BM25 for retrieval. Reuse its vocabulary and document frequencies
        # instead of decompressing every passage into duplicate `texts` and `lower` lists and
        # rescanning the whole corpus when the first DEEP_SEARCH arrives.
        self.bm25_index = db._load_bm25()
        self.n = max(1, int(text.sum()))
        if self.bm25_index:
            df = np.diff(self.bm25_index.weights.indptr)
            self.idf = {w: math.log((self.n + 1) / (int(df[i]) + 0.5))
                        for w, i in self.bm25_index.vocab.items()}
        else:
            self.idf = {}
        self.max_idf = math.log(self.n + 1) + 1
        doc_ids, doc_vecs = db.doc_vectors()
        self.doc_ids, self.doc_vecs = doc_ids, doc_vecs
        self.tag_map = db.tag_map()
        self.tag_names = [t for t in TAXONOMY if t in self.tag_map]
        self.tag_vecs = db.embed([f"{t}: {TAXONOMY[t]}" for t in self.tag_names]) if self.tag_names else None
        self.tag_vocab = {w for tag in self.tag_map for w in _tok(tag)}
        self._bm25_cache: dict[str, np.ndarray] = {}   # training revisits questions many times
        self._embed_cache: dict[str, np.ndarray] = {}

    def embed(self, text: str) -> np.ndarray:
        if text not in self._embed_cache:
            if len(self._embed_cache) > 20000:
                self._embed_cache.clear()
            self._embed_cache[text] = self.db.embed([text])[0]
        return self._embed_cache[text]

    def text_for_row(self, row: int) -> str:
        """Load text only for a selected text-chunk row; never materialize the full corpus."""
        chunk = self.db.get_chunk(int(self.chunk_ids[int(row)]))
        return chunk["text"] if chunk else ""

    def dense_scores(self, qvec: np.ndarray) -> np.ndarray:
        qvec = qvec.astype(self.matrix.dtype, copy=False)
        return (self.matrix @ qvec)[self.bm25_mask].astype(np.float32, copy=False)

    def dense_score(self, row: int, qvec: np.ndarray) -> float:
        qvec = qvec.astype(self.matrix.dtype, copy=False)
        return float(self.matrix[self.text_rows[int(row)]] @ qvec)

    # ---- question-level features ---------------------------------------------------------

    def candidate_terms(self, question: str) -> list[str]:
        words = _WORD.findall(question)
        terms = [w for w in words if w.lower() not in STOPWORDS and (len(w) > 2 or w.isdigit())]
        bigrams = [f"{a} {b}" for a, b in zip(words, words[1:])
                   if a.lower() not in STOPWORDS and b.lower() not in STOPWORDS]
        return list(dict.fromkeys(terms + bigrams))[:24]

    def term_features(self, term: str) -> np.ndarray:
        words = _tok(term)
        idf = min(self.idf.get(w, self.max_idf) for w in words) if words else 0.0
        return np.array([
            idf / self.max_idf,
            float(any(c.isdigit() for c in term)),
            float(sum(c.isupper() for c in term) >= 2),
            float(term[:1].isupper()),
            min(len(term), 20) / 20,
            float(any(w in self.tag_vocab for w in words)),
            float(" " in term),
            float(all(w not in self.idf for w in words)),  # term absent from the corpus
        ], dtype=np.float32)

    def question_features(self, question: str) -> np.ndarray:
        words = _WORD.findall(question)
        idfs = [self.idf.get(w.lower(), self.max_idf) for w in words] or [0.0]
        return np.array([
            min(len(words), 40) / 40,
            float(any(c.isdigit() for c in question)),
            min(sum(sum(ch.isupper() for ch in w) >= 2 for w in words), 4) / 4,
            float('"' in question),
            float(np.mean(idfs)) / self.max_idf,
        ], dtype=np.float32)

    # ---- actions: each returns chunk rows ranked best-first --------------------------------

    def _rank(self, scores: np.ndarray) -> np.ndarray:
        k = min(POOL_DEPTH, len(scores))
        top = np.argpartition(-scores, k - 1)[:k] if k else np.array([], dtype=int)
        top = top[np.isfinite(scores[top])]
        return top[np.argsort(-scores[top])]

    def dense(self, qvec):
        return self._rank(self.dense_scores(qvec))

    def bm25(self, question):
        if question not in self._bm25_cache:
            if len(self._bm25_cache) > 20000:
                self._bm25_cache.clear()
            scores = self.db.bm25_scores(question)[self.bm25_mask]
            self._bm25_cache[question] = self._rank(np.where(scores > 0, scores, -np.inf))
        return self._bm25_cache[question]

    def grep_terms(self, terms, qvec):
        terms = [t.lower() for t in terms if t]
        if not terms:
            return np.array([], dtype=int)
        dense = self.dense_scores(qvec)
        # Use the existing sparse term postings for exact-token matches. This preserves the
        # all-terms behavior without keeping another decompressed/lowercased copy of every passage.
        hit_all = np.ones(len(self.all_chunk_ids), dtype=bool)
        if self.bm25_index:
            for term in terms:
                for word in _tok(term):
                    hit_all &= self.bm25_index.get_scores([word]) > 0
        else:
            hit_all[:] = False
        hit = hit_all[self.bm25_mask]
        if not hit.any() and len(terms) > 1:  # clues may be spread over a paper: match at paper level
            papers = None
            for term in terms:
                for word in _tok(term):
                    if not self.bm25_index:
                        continue
                    rows = self.bm25_index.get_scores([word]) > 0
                    with_t = set(map(int, self.all_paper_ids[rows & self.bm25_mask]))
                    papers = with_t if papers is None else papers & with_t
            hit = np.isin(self.paper_ids, list(papers or []))
        return self._rank(np.where(hit, dense, -np.inf))

    def tag(self, qvec):
        if self.tag_vecs is None:
            return np.array([], dtype=int)
        best = self.tag_names[int(np.argmax(self.tag_vecs @ qvec))]
        allowed = np.isin(self.paper_ids, list(self.tag_map[best]))
        return self._rank(np.where(allowed, self.dense_scores(qvec), -np.inf))

    def doc_first(self, qvec, n_docs: int = 3):
        if not len(self.doc_ids):
            return np.array([], dtype=int)
        top_docs = self.doc_ids[np.argsort(-(self.doc_vecs @ qvec))[:n_docs]]
        return self._rank(np.where(np.isin(self.paper_ids, top_docs), self.dense_scores(qvec), -np.inf))

    def expand(self, question, pool_rows):
        if not len(pool_rows):
            return self.bm25(question)
        seen = set(_tok(question))
        counts = Counter(w for w in _tok(self.text_for_row(pool_rows[0])) if w not in seen and w not in STOPWORDS)
        extra = sorted(counts, key=lambda w: -counts[w] * self.idf.get(w, 0))[:5]
        expanded = f"{question} {' '.join(extra)}"
        qvec = self.embed(expanded)
        return _fuse([self.dense(qvec), self.bm25(expanded)])[:POOL_DEPTH]


def _fuse(lists) -> np.ndarray:
    scores = Counter()
    for ranked in lists:
        for rank, row in enumerate(ranked, 1):
            scores[int(row)] += 1 / (60 + rank)
    return np.array([r for r, _ in scores.most_common()], dtype=int)


class Policy:
    """2-layer MLP over the state + linear key-term scorer. Pure numpy forward pass."""

    def __init__(self, params: dict | None = None, state_dim: int | None = None, hidden: int = 64, seed: int = 0):
        if params is None:
            rng = np.random.default_rng(seed)
            params = {
                "W1": rng.normal(0, 1 / math.sqrt(state_dim), (state_dim, hidden)).astype(np.float32),
                "b1": np.zeros(hidden, np.float32),
                "W2": rng.normal(0, 0.01, (hidden, len(ACTIONS))).astype(np.float32),
                # Warm start: greedy decoding initially reproduces the strongest hand-designed strategy
                # (dense -> bm25 -> grep the key term -> stop); REINFORCE then improves on it.
                "b2": np.array([1.5, 1.4, 1.2, 0.0, 0.0, 0.0, 0.0, 0.3], np.float32),
                "wt": np.array([2.0, 1.0, 1.0, 0.5, 0.2, 0.3, 0.5, -1.0], np.float32),  # term scorer prior
            }
        self.p = params

    @classmethod
    def load(cls, path=POLICY_PATH):
        with np.load(path) as f:
            return cls({k: f[k] for k in f.files})

    def save(self, path=POLICY_PATH):
        np.savez_compressed(path, **self.p)

    def action_logits(self, state: np.ndarray) -> np.ndarray:
        h = np.tanh(state @ self.p["W1"] + self.p["b1"])
        return h @ self.p["W2"] + self.p["b2"]

    def term_scores(self, feats: np.ndarray) -> np.ndarray:
        return feats @ self.p["wt"]


def build_state(env: SearchEnv, qvec, qfeat, step: int, used: np.ndarray, pool_scores: Counter,
                sources: dict) -> np.ndarray:
    top = [r for r, _ in pool_scores.most_common(TOP_K)]
    agreement = np.mean([len(sources.get(r, ())) >= 2 for r in top]) if top else 0.0
    papers = len({int(env.paper_ids[r]) for r in top}) / TOP_K if top else 0.0
    best_dense = env.dense_score(top[0], qvec) if top else 0.0
    pool_feat = np.array([float(bool(top)), agreement, papers, best_dense,
                          (pool_scores.most_common(1)[0][1] * 30) if top else 0.0], np.float32)
    step_onehot = np.eye(MAX_STEPS + 1, dtype=np.float32)[min(step, MAX_STEPS)]
    return np.concatenate([qvec, qfeat, step_onehot, used.astype(np.float32), pool_feat])


def state_dim(embedding_dim: int) -> int:
    return embedding_dim + 5 + (MAX_STEPS + 1) + len(ACTIONS) + 5


def action_mask(step: int, used: np.ndarray) -> np.ndarray:
    mask = ~used.astype(bool)
    mask[ACTIONS.index("stop")] = step > 0          # search at least once
    if step >= MAX_STEPS:
        mask[:] = False
        mask[ACTIONS.index("stop")] = True
    return mask


def run_episode(env: SearchEnv, policy: Policy, question: str, rng=None, greedy: bool = True, record=None,
                top_k: int = TOP_K):
    """Run the policy on one question. Returns (top chunk rows, list of actions taken).

    With `record` (a list), stores (state, mask, action, term_feats, chosen_term_idx) for training.
    """
    qvec = env.embed(question)
    qfeat = env.question_features(question)
    terms = env.candidate_terms(question)
    tfeat = np.stack([env.term_features(t) for t in terms]) if terms else np.zeros((0, N_TERM_FEATURES), np.float32)
    used = np.zeros(len(ACTIONS), bool)
    pool, sources, taken = Counter(), {}, []

    for step in range(MAX_STEPS + 1):
        state = build_state(env, qvec, qfeat, step, used, pool, sources)
        mask = action_mask(step, used)
        logits = np.where(mask, policy.action_logits(state), -1e9)
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        a = int(np.argmax(probs)) if greedy else int(rng.choice(len(ACTIONS), p=probs))
        name = ACTIONS[a]
        chosen = []
        if name in ("grep_key", "grep_all") and len(terms):
            k = 1 if name == "grep_key" else min(3, len(terms))
            ts = policy.term_scores(tfeat)
            if greedy:
                chosen = list(np.argsort(-ts)[:k])
            else:
                remaining = list(range(len(terms)))
                for _ in range(k):
                    z = ts[remaining] - ts[remaining].max()
                    p = np.exp(z) / np.exp(z).sum()
                    pick = remaining[int(rng.choice(len(remaining), p=p))]
                    chosen.append(pick)
                    remaining.remove(pick)
        if record is not None:
            record.append((state, mask, a, tfeat, chosen))
        if name == "stop":
            break
        used[a] = True
        if name == "dense":
            ranked = env.dense(qvec)
        elif name == "bm25":
            ranked = env.bm25(question)
        elif name in ("grep_key", "grep_all"):
            ranked = env.grep_terms([terms[i] for i in chosen], qvec)
        elif name == "tag":
            ranked = env.tag(qvec)
        elif name == "doc_first":
            ranked = env.doc_first(qvec)
        else:
            ranked = env.expand(question, [r for r, _ in pool.most_common(1)])
        for rank, row in enumerate(ranked, 1):
            pool[int(row)] += 1 / (60 + rank)
            sources.setdefault(int(row), set()).add(name)
        taken.append(name if not chosen else f"{name}({', '.join(terms[i] for i in chosen)})")

    top, per_paper = [], Counter()
    for row, _ in pool.most_common():
        paper = int(env.paper_ids[row])
        if per_paper[paper] < 2:
            top.append(row)
            per_paper[paper] += 1
        if len(top) == top_k:
            break
    return top, taken


def rerank_rows(env: SearchEnv, question: str, rows, top_k: int = TOP_K):
    """Cross-encoder rerank of candidate chunk rows (falls back to the input order without the model)."""
    try:
        from reranker import available, rerank_texts
    except ImportError:
        from submission.reranker import available, rerank_texts
    rows = list(rows)
    if not rows or not available():
        return rows[:top_k]
    scores = rerank_texts(question, [env.text_for_row(r) for r in rows])
    return [rows[i] for i in np.argsort(-np.asarray(scores))][:top_k]


class RLSearcher:
    """Inference wrapper used by the DEEP_SEARCH tool."""

    def __init__(self, dbs, policy_path=POLICY_PATH):
        self.envs = [SearchEnv(db) for db in dbs if db._load_index()[0].size]
        self.policy = Policy.load(policy_path) if Path(policy_path).exists() else None
        try:
            from reranker import load_config
        except ImportError:
            from submission.reranker import load_config
        self.use_rerank = bool(load_config().get("rerank_deep_search"))

    def search(self, question: str, k: int = 4) -> tuple[list[dict], list[str]]:
        """Candidates from every DB (policy episode, or dense+bm25 fusion), then one global ordering:
        cross-encoder relevance when reranking is enabled, embedding similarity otherwise."""
        hits, trace = [], []
        depth = 10 if self.use_rerank else TOP_K
        for env in self.envs:
            if self.policy is None:  # no learned policy: plain dense + bm25 fusion
                rows, taken = _fuse([env.dense(env.embed(question)), env.bm25(question)])[:depth], ["dense", "bm25"]
            else:
                rows, taken = run_episode(env, self.policy, question, top_k=depth)
            trace += taken
            qvec = env.embed(question)
            dense = env.dense_scores(qvec)
            for row in rows:
                chunk = env.db.get_chunk(int(env.chunk_ids[row]))
                chunk["score"] = float(dense[row])
                hits.append(chunk)
        if self.use_rerank and hits:
            try:
                from reranker import rerank
            except ImportError:
                from submission.reranker import rerank
            return rerank(question, hits, top_n=k), trace + ["rerank"]
        hits.sort(key=lambda h: h["score"], reverse=True)
        return hits[:k], trace
