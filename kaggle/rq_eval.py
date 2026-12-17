# ===== Follow-up to v14: reranking (R) and quote-then-answer (Q) with the 32B, + the clean-corpus comparison =====
# R = window2 + titles + cross-encoder rerank of the top 60 fill candidates (candidate zip w2title_rr)
# Q = R + quote the deciding sentences, verbatim check, one retry with the failed quotes as feedback
# Compare against v14 noisy_RAG strict 68.3 / noisy_A 66.7 (same corpus, judge, model, temperature 0).
# Two corpus conditions: clean = the sample-question source PDFs; noisy = sources + ~110 arXiv distractors.
# Blocks (most important first, each judged + printed as soon as it finishes, deadline-guarded):
#   noisy: Simple RAG, A (submitted 55.24), E (window2 + title headers), C (E + gated consolidation)
#   clean: Simple RAG, E
# Decision rule: E must be >= Simple RAG on the STRICT judge in BOTH conditions.
# Extras after the blocks: strict2 judge (claim check for "nearly right" answers; kept only if it still ranks
# RAG > A and accepts the references) and the 32B's P(True) self-check on our answers (gate signal, AUROC).
import glob, json, os, re, shutil, subprocess, sys, threading, time, zipfile, requests
from concurrent.futures import ThreadPoolExecutor

T_START = time.time()
DEADLINE_S = float(os.environ.get("SEARCH_HOURS", "6.0")) * 3600  # stop starting new candidates after this
E2E = "/kaggle/working/patch/e2e"
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
OUT = "/kaggle/working/search_out"; CORPUS = "/kaggle/working/corpus"; MODEL_DIR = "/kaggle/working/olmo_tokenizer"
OLLAMA_MODEL = "olmo-3.1:32b-instruct"; NUM_CTX = 12288; PAR = 1; MAX_NEW = 768  # PAR=3 was slower on 2xT4
KIT = "https://raw.githubusercontent.com/jucls/IEEE-CIS-DSQA-Starter-Kit/main"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if not any(s in line for s in ("Warning", "warn(", "it/s]", "Batches")):
            print(line, end="", flush=True)
    return p.wait()


def save_zip():
    with zipfile.ZipFile("/kaggle/working/search_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(f"{OUT}/*"):
            zf.write(f, os.path.basename(f))


QFILE = f"{E2E}/e2e_sample_qa.json"
open(QFILE, "wb").write(requests.get(f"{KIT}/sample/sample_qa.json", timeout=60).content)
QS = json.load(open(QFILE, encoding="utf-8"))
QS = QS if isinstance(QS, list) else next(v for v in QS.values() if isinstance(v, list))

# ---- the lean package (51.43 code + variant switches) -------------------------------------------------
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
    p = os.path.join(PKG, mj); t = open(p).read()
    for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                     ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                     ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
        t = t.replace(new, old)
    open(p, "w").write(t)

# ---- corpus, tokenizer, Ollama ----------------------------------------------------------------------
os.makedirs(CORPUS, exist_ok=True)
got = 0


def fetch(item):
    i, d = item
    try:
        r = requests.get(d["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0 (research evaluation)"})
        if r.content[:4] == b"%PDF":
            open(f"{CORPUS}/doc{i:03d}.pdf", "wb").write(r.content); return 1
    except Exception as e:
        print("skip", d["url"][:80], e)
    return 0


_urls = json.load(open(f"{E2E}/e2e_corpus_urls.json", encoding="utf-8")) + json.load(open(f"{E2E}/e2e_distractor_urls.json", encoding="utf-8"))
with ThreadPoolExecutor(6) as ex:  # parallel
    got = sum(ex.map(fetch, enumerate(_urls)))
print(f"corpus_dir: {got} PDFs", flush=True)
from huggingface_hub import snapshot_download
snapshot_download("allenai/Olmo-3.1-32B-Instruct", local_dir=MODEL_DIR,
                  allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*", "config.json", "generation_config.json"])
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OLLAMA_SCHED_SPREAD="1", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="2", OLLAMA_FLASH_ATTENTION="1")
subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        requests.get("http://localhost:11434/api/version"); break
    except Exception:
        time.sleep(2)
assert sh(f"ollama pull {OLLAMA_MODEL} 2>&1 | tail -1") == 0

# the real evaluation image has pymupdf==1.28.2; Kaggle's does not (runs 6/7/10 silently indexed 0 corpus files)
sh(f"{sys.executable} -m pip install -q pymupdf==1.28.2 2>&1 | tail -2 || {sys.executable} -m pip install -q pymupdf 2>&1 | tail -2")
import pymupdf  # noqa: E402  (fail fast if the install did not work)
print("pymupdf", pymupdf.__version__, flush=True)

# ---- contexts: built once with the package's own retrieval --------------------------------------------
sys.path.insert(0, E2E)
import ollama_shim
ollama_shim.install(OLLAMA_MODEL, num_ctx=NUM_CTX)
os.chdir(PKG); sys.path.insert(0, PKG)
import main
tokenizer, _ = main._load(MODEL_DIR)
CTX = {}


def build_contexts(chunk_mode, fill_tokens):
    global CTX
    main.CHUNK_MODE, main.CONTEXT_FILL_TOKENS = chunk_mode, fill_tokens
    for k in [k for k in main._cache if isinstance(k, tuple)]:  # re-index the corpus for this chunking
        main._cache.pop(k)
    t0 = time.time()
    CTX = {q["id"]: main._build_context(q["question"], CORPUS, tokenizer) for q in QS}
    n_files = main._cache[("retrievers", CORPUS)][0].stats()["papers"]
    assert n_files > 0.8 * len(os.listdir(CORPUS)), f"corpus index has only {n_files} files"
    toks = sum(len(tokenizer(c, add_special_tokens=False)["input_ids"]) for c in CTX.values()) / len(CTX)
    print(f"contexts {chunk_mode}/{fill_tokens}: built in {time.time() - t0:.0f}s, {toks:.0f} tokens/q", flush=True)
TOK_LOCK = threading.Lock()


def generate(system, user, max_new=MAX_NEW, temperature=0.0):
    with TOK_LOCK:  # the HF tokenizer is not thread-safe
        prompt = tokenizer.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                               add_generation_prompt=True, tokenize=False)
    r = requests.post("http://localhost:11434/api/generate", timeout=3600, json={
        "model": OLLAMA_MODEL, "prompt": prompt, "raw": True, "stream": False,
        "options": {"temperature": temperature, "num_predict": max_new, "num_ctx": NUM_CTX}}).json()
    return r.get("response", "").strip()


# ---- fast judge (score mode, cached, parallel), same Ollama model and num_ctx -> no reload -------------
os.environ.update(E2E_JUDGE_MODE="score", E2E_JUDGE_WORKERS=str(PAR), E2E_JUDGE_NUM_CTX=str(NUM_CTX),
                  E2E_JUDGE_CACHE=f"{OUT}/judge_cache.json")
src = open(f"{E2E}/e2e_judge.py", encoding="utf-8").read().split("\ndef calibrate")[0]
_argv = sys.argv; sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; J = {"__name__": "judge"}; exec(src, J); sys.argv = _argv
THRESH = J["THRESHOLD"]
QBY = {q["id"]: q for q in QS}




# ---- the two corpus conditions ---------------------------------------------------------------------
N_SRC = len(json.load(open(f"{E2E}/e2e_corpus_urls.json", encoding="utf-8")))
CLEAN, NOISY = "/kaggle/working/corpus_clean", CORPUS
os.makedirs(CLEAN, exist_ok=True)
for f in os.listdir(NOISY):
    if int(re.search(r"(\d+)", f).group(1)) < N_SRC:
        shutil.copy(os.path.join(NOISY, f), os.path.join(CLEAN, f))
print(f"corpus clean {len(os.listdir(CLEAN))} PDFs | noisy {len(os.listdir(NOISY))} PDFs", flush=True)

# ---- the organisers' Simple RAG package (as in run 7) -----------------------------------------------
open(f"{E2E}/rag_main.py", "wb").write(requests.get(f"{KIT}/02_rag/main.py", timeout=60).content)
sh(f"{sys.executable} -m pip install -q docling==2.127.0 2>&1 | tail -2")
RAG = "/kaggle/working/pkg_rag_base"
shutil.rmtree(RAG, ignore_errors=True); os.makedirs(RAG)
shutil.copy(f"{E2E}/rag_main.py", f"{RAG}/main.py")
# our package's main.py sets HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1 on import (offline evaluation): the two
# downloads below need the hub, so they explicitly run online (version 13 failed here)
ONLINE = "HF_HUB_OFFLINE=0 TRANSFORMERS_OFFLINE=0 HF_DATASETS_OFFLINE=0"
assert sh(f"cd {RAG} && {ONLINE} docling-tools models download layout -o ./docling_models") == 0
assert sh(f"cd {RAG} && {ONLINE} {sys.executable} -c \"from sentence_transformers import SentenceTransformer; "
          f"SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('embed_model')\"") == 0


# ---- judging ------------------------------------------------------------------------------------------
def judge(mode, answers):
    os.environ["E2E_JUDGE_MODE"] = mode
    JJ = {"__name__": "j_" + mode}; _a = sys.argv; sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; exec(src, JJ); sys.argv = _a
    ids = [q["id"] for q in QS]
    v = JJ["judge_many"]([(QBY[i], answers.get(str(i), "")) for i in ids])
    oks = {str(i): ok for i, (ok, _) in zip(ids, v)}
    dom, typ = {}, {}
    for q in QS:
        dom.setdefault(q["domain"], []).append(oks[str(q["id"])])
        typ.setdefault(q.get("question_type", "?"), []).append(oks[str(q["id"])])
    acc = sum(sum(x) / len(x) for x in dom.values()) / len(dom)
    return acc, oks, {d: round(sum(x) / len(x), 2) for d, x in dom.items()}, {t: round(sum(x) / len(x), 2) for t, x in typ.items()}


RESULTS = {}
PT_TODO = {}  # block -> {qid: first 3k tokens of the context}, for the P(True) extra
SELF_CHECK = """Context:
{context}

Question: {question}

Proposed answer:
{answer}

Judge the proposed answer against the context. Is it correct, and does it answer the question that was actually
asked (not a related one), without contradicting the context? Reply with exactly one word: True or False."""


def p_true(question, context, answer):
    import math
    r = requests.post("http://localhost:11434/api/chat", timeout=1800, json={
        "model": OLLAMA_MODEL, "stream": False, "logprobs": True, "top_logprobs": 10,
        "options": {"temperature": 0, "num_predict": 1, "num_ctx": NUM_CTX},
        "messages": [{"role": "user", "content": SELF_CHECK.format(context=context, question=question, answer=answer)}]}).json()
    top = {t["token"].strip().lower(): t["logprob"] for t in (r.get("logprobs") or [{}])[0].get("top_logprobs", [])}
    pt, pf = math.exp(top.get("true", -99)), math.exp(top.get("false", -99))
    return pt / (pt + pf) if pt + pf > 0 else 0.5


def auroc(scores, labels):
    pos = [x for x, y in zip(scores, labels) if y]; neg = [x for x, y in zip(scores, labels) if not y]
    return float("nan") if not pos or not neg else sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / (len(pos) * len(neg))


def extras():
    os.environ["E2E_JUDGE_MODE"] = "strict2"
    full = open(f"{E2E}/e2e_judge.py", encoding="utf-8").read()
    cal = "\ndef calibrate" + full.split("\ndef calibrate")[1].split("\nreport = ")[0]  # calibrate() only, no CLI part
    JJ = {"__name__": "j_cal"}; _a = sys.argv; sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; exec(src + cal, JJ); sys.argv = _a
    RESULTS["_strict2_calibration"] = JJ["calibrate"]()
    json.dump(RESULTS, open(f"{OUT}/robust_results.json", "w", encoding="utf-8"), indent=1); save_zip()
    for name in ["noisy_E", "noisy_A", "clean_E"]:
        if name not in PT_TODO or name not in RESULTS or time.time() - T_START > DEADLINE_S + 1800:
            continue
        ans = json.load(open(f"{OUT}/answers_{name}.json", encoding="utf-8"))
        pt = {i: p_true({str(k): v for k, v in QBY.items()}[i]["question"], c, ans.get(i, ""))
              for i, c in PT_TODO[name].items()}
        oks = RESULTS[name]["strict"]["oks"]
        lab = [oks[i] for i in pt]; sc = [pt[i] for i in pt]
        RESULTS[name]["p_true"] = pt
        RESULTS[name]["p_true_auroc"] = a = auroc(sc, lab)
        cuts = {c: (sum(x < c for x in sc), sum(x < c and not y for x, y in zip(sc, lab))) for c in (0.3, 0.5, 0.7)}
        print(f"[P(True) 32B] {name}: AUROC vs strict {a:.3f} | wrong {lab.count(False)} | "
              + " ".join(f"<{c}: flags {f} catches {w}" for c, (f, w) in cuts.items()), flush=True)
        json.dump(RESULTS, open(f"{OUT}/robust_results.json", "w", encoding="utf-8"), indent=1); save_zip()


def report(name, answers):
    json.dump(answers, open(f"{OUT}/answers_{name}.json", "w", encoding="utf-8"), indent=1)
    RESULTS[name] = {}
    for mode in ["strict", "strict2", "score"]:  # same three judges as v14
        acc, oks, dom, typ = judge(mode, answers)
        RESULTS[name][mode] = {"acc": acc, "oks": oks, "dom": dom, "type": typ}
        print(f"[{mode}] {name}: {100 * acc:.1f} {dom} | by type {typ}", flush=True)
    json.dump(RESULTS, open(f"{OUT}/robust_results.json", "w", encoding="utf-8"), indent=1)
    save_zip()


# ---- blocks -------------------------------------------------------------------------------------------
_cfg = {}


def ours(name, corpus, chunk, title, consolidate=False, rerank=0, quote=False, sandwich=False, mark=False, cad=0.0):
    global _cfg
    if _cfg != {"chunk": chunk, "title": title, "corpus": corpus}:  # re-index for a different chunking / embedding text
        for k in [k for k in main._cache if isinstance(k, tuple)]:
            main._cache.pop(k)
        _cfg = {"chunk": chunk, "title": title, "corpus": corpus}
    main.LEAN, main.CONTEXT_FILL_TOKENS, main.FILL_KB_K, main.CONTEXT_ORDER, main.FILL_MIN_REL = True, 9000, 0, "rank", 0.0
    main.CHUNK_MODE, main.CHUNK_TITLE, main.CONSOLIDATE = chunk, title, consolidate
    main.FILL_RERANK, main.QUOTE_FIRST = rerank, quote
    main.QUESTION_SANDWICH, main.MARK_TERMS, main.CAD_ALPHA = sandwich, mark, cad
    main.QUOTE_STATS.update(calls=0, retries=0, unverified=0)
    main.LEAN_PROMPT = ("You are a scientific expert. Answer the following question as accurately and concisely as "
                        "possible based on your knowledge.")
    t0, answers, nc = time.time(), {}, 0
    PT_TODO[name] = {}
    for q in QS:
        ctx = main._build_context(q["question"], corpus, tokenizer)
        PT_TODO[name][str(q["id"])] = tokenizer.decode(tokenizer(ctx, add_special_tokens=False)["input_ids"][:3000])
        r = main._lean_gated(q["question"], ctx, corpus, tokenizer, model, 0.0)
        answers[str(q["id"])] = r["final"]; nc += r["consolidated"]
    print(f"[{name}] generated in {time.time() - t0:.0f}s" + (f", consolidated {nc}/{len(QS)}" if consolidate else "")
          + (f", quote stats {main.QUOTE_STATS}" if quote else ""), flush=True)
    report(name, answers)


def rag(name, corpus):
    t0, out = time.time(), f"{OUT}/raw_{name}.json"
    sh(f"cd {RAG} && E2E_NUM_CTX={NUM_CTX} PYTHONIOENCODING=utf-8 {sys.executable} -u {E2E}/e2e_one.py {RAG} {corpus} {MODEL_DIR} "
       f"{QFILE} {out} {OLLAMA_MODEL} 2>&1 | grep -v 'it/s' | tail -3")
    d = json.load(open(out, encoding="utf-8"))
    print(f"[{name}] generated in {time.time() - t0:.0f}s", flush=True)
    report(name, {str(r["id"]): r["answer"] for r in d["results"]})


model = main._load(MODEL_DIR)[1]
BLOCKS = [("noisy_R", lambda: ours("noisy_R", NOISY, "window2", True, rerank=60)),
          ("noisy_Q", lambda: ours("noisy_Q", NOISY, "window2", True, rerank=60, quote=True)),
          ("noisy_S", lambda: ours("noisy_S", NOISY, "window2", True, rerank=60, sandwich=True, mark=True)),
          ("noisy_SC", lambda: ours("noisy_SC", NOISY, "window2", True, rerank=60, sandwich=True, cad=0.5)),
          ("clean_R", lambda: ours("clean_R", CLEAN, "window2", True, rerank=60)),
          ("clean_RAG", lambda: rag("clean_RAG", CLEAN)),  # v14 may already provide it
          ("noisy_C", lambda: ours("noisy_C", NOISY, "window2", True, rerank=60, consolidate=True))]
try:
    for name, fn in BLOCKS:
        if time.time() - T_START > DEADLINE_S:
            print(f"deadline: skipping {name}", flush=True)
            continue
        try:
            fn()
        except Exception as e:
            import traceback; traceback.print_exc(); print(f"[{name}] FAILED: {e!r}", flush=True)
    print("\n==== SUMMARY (strict judge = decision; fast judge in brackets) ====", flush=True)
    for cond in ["clean", "noisy"]:
        rag_r = RESULTS.get(f"{cond}_RAG")
        for n in [k for k in RESULTS if k.startswith(cond + "_") and "strict2" in RESULTS[k]]:
            r = RESULTS[n]
            gap = "" if not rag_r or n.endswith("RAG") else (
                f" | vs RAG strict {100 * (r['strict']['acc'] - rag_r['strict']['acc']):+.1f}, flips (id, RAG, ours): "
                f"{[(i, int(rag_r['strict']['oks'][i]), int(ok)) for i, ok in r['strict']['oks'].items() if ok != rag_r['strict']['oks'][i]]}")
            g2 = "" if not rag_r or n.endswith("RAG") else f" | strict2 vs RAG {100 * (r['strict2']['acc'] - rag_r['strict2']['acc']):+.1f}"
            print(f"{n:10s} strict {100 * r['strict']['acc']:5.1f} strict2 {100 * r['strict2']['acc']:5.1f} "
                  f"(fast {100 * r['score']['acc']:5.1f}){gap}{g2}", flush=True)
    if {"noisy_RAG", "noisy_A"} <= set(RESULTS):
        for m in ["strict", "strict2"]:
            ok = RESULTS["noisy_RAG"][m]["acc"] > RESULTS["noisy_A"][m]["acc"]
            print(f"LEADERBOARD ORDER (RAG > A) on {m}: {'AGREES' if ok else 'DISAGREES'}", flush=True)
    # v14 already ran the judge calibration and the P(True) extras
finally:
    save_zip()
    print("saved /kaggle/working/search_results.zip", flush=True)
