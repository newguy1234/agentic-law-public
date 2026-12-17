# ===== Kaggle CPU run (no GPU quota): QASA at full scale + a genetic-fuzzy context-sufficiency gate =====
# 1. Retrieval of the submission package on all 1,488 answerable QASA questions with gold evidence (109 papers):
#    does the gold evidence reach the context? (no LLM; 6-word shingle overlap >= 50% = found)
# 2. Genetic-fuzzy system (GFS): fuzzy rules over retrieval-only signals that predict, BEFORE generation,
#    whether the context is sufficient (gold evidence present). Rules + membership functions are evolved by a
#    GA; evaluation is 5-fold cross-validation grouped by paper (no paper in both train and test).
#    Baselines: best single signal, logistic regression on the same signals.
import glob, json, os, re, shutil, subprocess, sys, time, zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import requests

T0 = time.time()
E2E = "/kaggle/working/patch/e2e"
OUT = "/kaggle/working/gfs_out"; os.makedirs(OUT, exist_ok=True)
QDIR = "/kaggle/working/qasa"; PDFS = f"{QDIR}/pdfs"; os.makedirs(PDFS, exist_ok=True)
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
RNG = np.random.default_rng(0)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def save():
    with zipfile.ZipFile("/kaggle/working/gfs_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(f"{OUT}/*"):
            zf.write(f, os.path.basename(f))


# ---- the package (git-HEAD base + patches, as in the e2e runs) ------------------------------------------
def apply_patch(path, patch):
    import hashlib
    src = open(path, encoding="utf-8").read().replace("\r\n", "\n")
    assert hashlib.md5(src.encode()).hexdigest() == patch["base_md5"], f"unexpected base for {path}"
    lines = src.split("\n")
    for i1, i2, new in reversed(patch["ops"]):
        lines[i1:i2] = new
    out = "\n".join(lines)
    assert hashlib.md5(out.encode()).hexdigest() == patch["out_md5"], f"patch mismatch for {path}"
    open(path, "w", encoding="utf-8").write(out)


PKG = "/kaggle/working/pkg_lean"
shutil.rmtree(PKG, ignore_errors=True); shutil.copytree(BASE, PKG)
for f in os.listdir(f"{E2E}/v51"):
    if f.endswith(".patch.json"):
        apply_patch(os.path.join(PKG, f[:-len(".patch.json")]), json.load(open(f"{E2E}/v51/{f}")))
    else:
        shutil.copy(f"{E2E}/v51/{f}", f"{PKG}/{f}")
for mj in ["embed_model/modules.json", "rerank_model/modules.json"]:  # Kaggle's sentence-transformers is older
    p = os.path.join(PKG, mj)
    if os.path.exists(p):
        t = open(p).read()
        for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                         ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                         ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
            t = t.replace(new, old)
        open(p, "w").write(t)
subprocess.run(f"{sys.executable} -m pip install -q pymupdf==1.28.2", shell=True)
import pymupdf  # noqa: E402,F401

# ---- QASA data + papers -------------------------------------------------------------------------------
qasa = list(requests.get("https://raw.githubusercontent.com/lgresearch/QASA/main/data/testset_answerable_1554_v1.1.json",
                         timeout=120).json().values())
arx = sorted({x["arxiv_id"].strip() for x in qasa if x.get("arxiv_id")})


def fetch(aid):
    dst = f"{PDFS}/{aid.replace('/', '_')}.pdf"
    for attempt in range(3):
        try:
            r = requests.get(f"https://arxiv.org/pdf/{aid}", timeout=90, headers={"User-Agent": "research evaluation (QASA)"})
            if r.content[:4] == b"%PDF":
                open(dst, "wb").write(r.content); return 1
        except Exception:
            pass
        time.sleep(3 * (attempt + 1))
    return 0


with ThreadPoolExecutor(3) as ex:  # polite to arXiv
    got = sum(ex.map(fetch, arx))
have = {p[:-4] for p in os.listdir(PDFS)}
QS = [x for x in qasa if x.get("arxiv_id") and x["arxiv_id"].strip().replace("/", "_") in have
      and any(len(e.get("context", "").split()) >= 15 for e in x["evidential_info"])]
log(f"QASA: {got}/{len(arx)} papers downloaded, {len(QS)} questions over {len({x['paper_id'] for x in QS})} papers")

# ---- retrieval ------------------------------------------------------------------------------------------
os.chdir(PKG); sys.path.insert(0, PKG)
import main  # noqa: E402
from reranker import rerank_texts  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
TOKDIR = "/kaggle/working/olmo_tok"
subprocess.run(f"HF_HUB_OFFLINE=0 {sys.executable} -c \"from huggingface_hub import snapshot_download; snapshot_download("
               f"'allenai/Olmo-3.1-32B-Instruct', local_dir='{TOKDIR}', allow_patterns=['tokenizer*', 'special_tokens_map.json'])\"",
               shell=True)
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(TOKDIR)
main.LEAN, main.FILL_KB_K, main.CHUNK_MODE, main.CHUNK_TITLE = True, 0, "window2", True


def shingles(text, n=6):
    t = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(t[i:i + n]) for i in range(max(0, len(t) - n + 1))}


GOLD = [[shingles(e["context"]) for e in x["evidential_info"] if len(e.get("context", "").split()) >= 15] for x in QS]


def found(ctx, gold):
    have = shingles(ctx)
    f = [len(g & have) / len(g) >= 0.5 for g in gold if g]
    return any(f), (sum(f) / len(f) if f else 0.0)


def variant(name, fill, rerank):
    main.CONTEXT_FILL_TOKENS, main.FILL_RERANK = fill, rerank
    t = time.time(); hit, cov, toks = [], [], []
    for x, g in zip(QS, GOLD):
        ctx = main._build_context(x["question"], PDFS, tok)
        h, c = found(ctx, g); hit.append(h); cov.append(c)
        toks.append(len(tok(ctx, add_special_tokens=False)["input_ids"]))
    r = {"hit": float(np.mean(hit)), "coverage": float(np.mean(cov)), "ctx_tokens": float(np.mean(toks)),
         "s_per_q": (time.time() - t) / len(QS), "labels": [bool(v) for v in hit]}
    log(f"{name:22s} gold-evidence hit {100 * r['hit']:5.1f} | coverage {100 * r['coverage']:5.1f} | "
        f"{r['ctx_tokens']:.0f} tokens | {r['s_per_q']:.2f} s/q  (n={len(QS)}, 95% CI +-{196 * np.sqrt(r['hit'] * (1 - r['hit']) / len(QS)):.1f})")
    return r


RES = {"n_questions": len(QS)}
RES["fill9k"] = variant("fill9k (no rerank)", 9000, 0)
RES["fill9k_rr60"] = variant("fill9k + rerank60", 9000, 60)
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "labels"} if isinstance(v, dict) else v for k, v in RES.items()},
          open(f"{OUT}/retrieval.json", "w"), indent=1); save()

# ---- retrieval-only signals per question (computed BEFORE any generation) --------------------------------
corpus = main._cache[("retrievers", PDFS)][0]
ids, kinds, chunk_papers, matrix = corpus._load_index()
FEATS = ["rr_top", "rr_gap", "rr_pos", "dense_top", "dense_gap", "bm25_top", "agree", "paper_conc", "qcov", "q_len"]


def signals(q):
    dense = matrix @ corpus.embed([q])[0]
    bm = corpus.bm25_scores(q)
    d20, b20 = set(np.argsort(-dense)[:20]), set(np.argsort(-bm)[:20])
    hits = corpus.search(q, k=60, max_per_paper=10)
    raw = np.asarray(rerank_texts(q, [h["text"] for h in hits], "cpu"), dtype=float) if hits else np.zeros(1)
    rr = np.sort(raw)[::-1]
    top_src = [hits[i]["source"] for i in np.argsort(-raw)[:10]] if hits else []
    conc = max(top_src.count(s) for s in set(top_src)) / len(top_src) if top_src else 0.0
    qk = main._key_terms(q)
    ctx = " ".join(h["text"] for h in hits[:30]).lower()
    return [rr[0], rr[0] - rr[1:6].mean() if len(rr) > 1 else 0.0, float((rr > 0).sum()),
            float(np.max(dense)), float(np.max(dense) - np.sort(dense)[-20:].mean()),
            float(np.log1p(np.max(bm))), len(d20 & b20) / 20, conc,
            (sum(k in ctx for k in qk) / len(qk)) if qk else 1.0, float(len(q.split()))]


t = time.time()
X = np.array([signals(x["question"]) for x in QS], dtype=float)
Y = np.array(RES["fill9k_rr60"]["labels"], dtype=bool)  # sufficient = gold evidence in the shipped context
G = np.array([x["paper_id"] for x in QS])
np.save(f"{OUT}/X.npy", X); np.save(f"{OUT}/Y.npy", Y)
log(f"signals for {len(QS)} questions in {time.time() - t:.0f}s; sufficient {Y.mean():.3f}")


def auroc(s, y):
    s, y = np.asarray(s), np.asarray(y, bool)
    pos, neg = s[y], s[~y]
    if not len(pos) or not len(neg):
        return float("nan")
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1.0  # ties rare (continuous signals)
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


for i, f in enumerate(FEATS):
    log(f"single signal {f:11s} AUROC {auroc(X[:, i], Y):.3f}")


# ---- genetic-fuzzy system (zero-order Takagi-Sugeno, Ruspini partitions low/med/high per signal) ----------
R, F = 6, len(FEATS)


def pct(train, x):  # percentile normalisation fitted on the training fold only
    s = np.sort(train, axis=0)
    return np.stack([np.searchsorted(s[:, j], x[:, j]) / len(s) for j in range(x.shape[1])], 1)


def memberships(Xn, m):  # Xn: N x F in [0,1]; m: F mid points -> N x F x 4 (dc, low, med, high)
    low = np.clip(1 - Xn / m, 0, 1)
    high = np.clip((Xn - m) / (1 - m), 0, 1)
    med = 1 - low - high
    return np.stack([np.ones_like(Xn), low, med, high], -1)


def predict(g, Xn):
    ant, cons, m = g
    mu = memberships(Xn, m)  # N F 4
    fire = np.prod(np.take_along_axis(mu[:, None, :, :], ant[None, :, :, None], 3)[..., 0], axis=2)  # N R
    w = fire.sum(1)
    return np.where(w > 1e-9, (fire * cons).sum(1) / np.maximum(w, 1e-9), 0.5)


def random_genome():
    ant = np.where(RNG.random((R, F)) < 0.75, 0, RNG.integers(1, 4, (R, F)))  # sparse rules (interpretable)
    return [ant, RNG.random(R), RNG.uniform(0.3, 0.7, F)]


def fitness(g, Xn, y):
    return auroc(predict(g, Xn), y) - 0.002 * int((g[0] > 0).sum())  # parsimony: fewer antecedents


def evolve(Xn, y, pop=80, gens=120):
    P = [random_genome() for _ in range(pop)]
    fit = np.array([fitness(g, Xn, y) for g in P])
    for _ in range(gens):
        elite = [P[i] for i in np.argsort(-fit)[:2]]
        kids = []
        while len(kids) < pop - 2:
            a, b = (P[max(RNG.choice(pop, 3, replace=False), key=lambda i: fit[i])] for _ in range(2))
            mask = RNG.random((R, F)) < 0.5
            ant = np.where(mask, a[0], b[0]).copy()
            cons = np.where(RNG.random(R) < 0.5, a[1], b[1]).copy()
            m = np.where(RNG.random(F) < 0.5, a[2], b[2]).copy()
            flip = RNG.random((R, F)) < 0.04
            ant[flip] = np.where(RNG.random(flip.sum()) < 0.5, 0, RNG.integers(1, 4, flip.sum()))
            cons = np.clip(cons + (RNG.random(R) < 0.2) * RNG.normal(0, 0.15, R), 0, 1)
            m = np.clip(m + (RNG.random(F) < 0.2) * RNG.normal(0, 0.05, F), 0.1, 0.9)
            kids.append([ant, cons, m])
        P = elite + kids
        fit = np.array([fitness(g, Xn, y) for g in P])
    return P[int(np.argmax(fit))]


def rules_text(g):
    names = ["", "LOW", "MED", "HIGH"]
    out = []
    for r in range(R):
        terms = [f"{FEATS[j]} is {names[g[0][r, j]]}" for j in range(F) if g[0][r, j] > 0]
        out.append(f"IF {' AND '.join(terms) or 'always'} THEN sufficient = {g[1][r]:.2f}")
    return out


papers = np.unique(G); RNG.shuffle(papers)
folds = np.array_split(papers, 5)
from sklearn.linear_model import LogisticRegression  # noqa: E402
scores = {"gfs": np.zeros(len(Y)), "logreg": np.zeros(len(Y)), "best_single": np.zeros(len(Y))}
for k, fp in enumerate(folds):
    te = np.isin(G, fp); tr = ~te
    Xtr, Xte = pct(X[tr], X[tr]), pct(X[tr], X[te])
    g = evolve(Xtr, Y[tr])
    scores["gfs"][te] = predict(g, Xte)
    lr = LogisticRegression(max_iter=2000).fit(Xtr, Y[tr]); scores["logreg"][te] = lr.predict_proba(Xte)[:, 1]
    j = int(np.argmax([abs(auroc(Xtr[:, i], Y[tr]) - 0.5) for i in range(F)]))
    sgn = 1 if auroc(Xtr[:, j], Y[tr]) >= 0.5 else -1
    scores["best_single"][te] = sgn * Xte[:, j]
    log(f"fold {k + 1}: held-out AUROC gfs {auroc(scores['gfs'][te], Y[te]):.3f} | logreg "
        f"{auroc(scores['logreg'][te], Y[te]):.3f} | best single ({FEATS[j]}) {auroc(scores['best_single'][te], Y[te]):.3f}")

summary = {}
for name, s in scores.items():
    a = auroc(s, Y)
    flag = s <= np.quantile(s, 0.30)  # gate: spend the extra retrieval on the 30% least sufficient
    summary[name] = {"auroc": a, "flag30_recall_of_misses": float((flag & ~Y).sum() / max(1, (~Y).sum())),
                     "flag30_precision": float((flag & ~Y).sum() / max(1, flag.sum()))}
    log(f"CV {name:12s} AUROC {a:.3f} | flag 30%: catches {100 * summary[name]['flag30_recall_of_misses']:.0f}% of "
        f"misses, precision {100 * summary[name]['flag30_precision']:.0f}% (base miss rate {100 * (~Y).mean():.0f}%)")
final = evolve(pct(X, X), Y)
for line in rules_text(final):
    log("RULE", line)
RES["gfs"] = {"summary": summary, "rules": rules_text(final), "features": FEATS, "mid_points": final[2].tolist()}
json.dump({k: {kk: vv for kk, vv in v.items() if kk != "labels"} if isinstance(v, dict) else v for k, v in RES.items()},
          open(f"{OUT}/results.json", "w"), indent=1); save()

# ---- remaining retrieval checks (lower priority) ---------------------------------------------------------
for name, fill, rr in [("fill9k_rr30", 9000, 30), ("fill6k_rr60", 6000, 60), ("fill12k_rr60", 12000, 60)]:
    RES[name] = variant(name, fill, rr)
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "labels"} if isinstance(v, dict) else v for k, v in RES.items()},
              open(f"{OUT}/results.json", "w"), indent=1); save()
log("done")
