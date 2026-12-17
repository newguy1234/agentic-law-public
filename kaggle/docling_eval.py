# ===== Kaggle CPU run: Docling layout parsing vs our PyMuPDF windows on full QASA (paired, same questions) =====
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
OUT = "/kaggle/working/docling_out"; os.makedirs(OUT, exist_ok=True)
QDIR = "/kaggle/working/qasa"; PDFS = f"{QDIR}/pdfs"; os.makedirs(PDFS, exist_ok=True)
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
RNG = np.random.default_rng(0)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f} min]", *a, flush=True)


def save():
    with zipfile.ZipFile("/kaggle/working/docling_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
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

# ---- retrieval: same package, two parsers ---------------------------------------------------------------
subprocess.run(f"{sys.executable} -m pip install -q docling==2.127.0", shell=True)
subprocess.run(f"cd {PKG} && HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 docling-tools models download layout -o ./docling_models",
               shell=True)
os.chdir(PKG); sys.path.insert(0, PKG)
import main  # noqa: E402
TOKDIR = "/kaggle/working/olmo_tok"
subprocess.run(f"HF_HUB_OFFLINE=0 {sys.executable} -c \"from huggingface_hub import snapshot_download; snapshot_download("
               f"'allenai/Olmo-3.1-32B-Instruct', local_dir='{TOKDIR}', allow_patterns=['tokenizer*', 'special_tokens_map.json'])\"",
               shell=True)
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(TOKDIR)
main.LEAN, main.FILL_KB_K, main.CHUNK_TITLE = True, 0, True


def shingles(text, n=6):
    t = re.findall(r"[a-z0-9]+", text.lower())
    return {" ".join(t[i:i + n]) for i in range(max(0, len(t) - n + 1))}


GOLD = [[shingles(e["context"]) for e in x["evidential_info"] if len(e.get("context", "").split()) >= 15] for x in QS]
RES = {"n_questions": len(QS)}


def variant(name, chunk, fill, rerank):
    if main.CHUNK_MODE != chunk:
        for k in [k for k in main._cache if isinstance(k, tuple)]:
            main._cache.pop(k)
    main.CHUNK_MODE, main.CONTEXT_FILL_TOKENS, main.FILL_RERANK = chunk, fill, rerank
    t = time.time()
    main._build_context(QS[0]["question"], PDFS, tok)  # index (parse) the corpus
    t_index = time.time() - t
    t = time.time(); hit, cov = [], []
    for x, g in zip(QS, GOLD):
        have = shingles(main._build_context(x["question"], PDFS, tok))
        f = [len(gg & have) / len(gg) >= 0.5 for gg in g if gg]
        hit.append(any(f)); cov.append(sum(f) / len(f) if f else 0.0)
    r = {"hit": float(np.mean(hit)), "coverage": float(np.mean(cov)), "index_s": t_index,
         "s_per_q": (time.time() - t) / len(QS), "labels": [bool(v) for v in hit]}
    log(f"{name:24s} gold-evidence hit {100 * r['hit']:5.1f} | coverage {100 * r['coverage']:5.1f} | "
        f"index {t_index / 60:.1f} min | {r['s_per_q']:.2f} s/q (n={len(QS)})")
    RES[name] = r
    json.dump({k: {kk: vv for kk, vv in v.items() if kk != "labels"} if isinstance(v, dict) else v for k, v in RES.items()},
              open(f"{OUT}/results.json", "w"), indent=1); save()
    return r


def paired(a, b):
    la, lb = np.array(RES[a]["labels"]), np.array(RES[b]["labels"])
    wins, losses = int((lb & ~la).sum()), int((la & ~lb).sum())
    from scipy.stats import binomtest
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    log(f"PAIRED {b} vs {a}: +{wins} questions found / -{losses} lost (McNemar exact p = {p:.4f})")


variant("window2_fill9k", "window2", 9000, 0)
variant("docling_fill9k", "docling", 9000, 0)
paired("window2_fill9k", "docling_fill9k")
variant("docling_fill9k_rr60", "docling", 9000, 60)
paired("docling_fill9k", "docling_fill9k_rr60")
variant("docling_fill6k_rr60", "docling", 6000, 60)
log("done")
