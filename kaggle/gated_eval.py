# ===== Gated self-consolidation vs the plain lean answer (submitted 55.24 config), one Kaggle run =====
# Corpus = the sample-question sources + ~110 arXiv distractor papers (the hidden corpus is larger than our
# 70 PDFs; few distractors flattered the context fill). For each question the package's own _lean_gated()
# returns the first (plain) answer and the final (consolidated when the gate fails) answer; both are judged
# with the fast judge AND the strict judge (the one whose ordering matched the leaderboard).
import glob, json, os, re, shutil, subprocess, sys, threading, time, zipfile, requests
from concurrent.futures import ThreadPoolExecutor

T_START = time.time()
DEADLINE_S = float(os.environ.get("SEARCH_HOURS", "1.6")) * 3600  # stop starting new candidates after this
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
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL=str(PAR), OLLAMA_FLASH_ATTENTION="1")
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



import re as _re
main.LEAN, main.CONSOLIDATE, main.CHUNK_MODE, main.CONTEXT_FILL_TOKENS, main.FILL_KB_K = True, True, "window", 9000, 0
main.LEAN_PROMPT = ("You are a scientific expert. Answer the following question as accurately and concisely as possible "
                    "based on your knowledge.")
model = main._load(MODEL_DIR)[1]
t0 = time.time()
CTX = {q["id"]: main._build_context(q["question"], CORPUS, tokenizer) for q in QS}  # A: corpus only (submitted)
main.CONTEXT_ORDER = "edges"  # D: A with the best passages at both ends (lost-in-the-middle reordering)
CTX_D = {q["id"]: main._build_context(q["question"], CORPUS, tokenizer) for q in QS}
main.CONTEXT_ORDER = "rank"
main.FILL_KB_K = 6  # B/C: knowledge base + corpus, both sources
CTX_B = {q["id"]: main._build_context(q["question"], CORPUS, tokenizer) for q in QS}
n_files = main._cache[("retrievers", CORPUS)][0].stats()["papers"]
assert n_files > 0.8 * len(os.listdir(CORPUS)), f"corpus index has only {n_files} files"
print(f"corpus {n_files} files; contexts built in {time.time() - t0:.0f}s, "
      f"{sum(len(tokenizer(c, add_special_tokens=False)['input_ids']) for c in CTX.values()) / len(CTX):.0f} tokens/q", flush=True)
rows = []
try:
    for i, q in enumerate(QS):
        t = time.time()
        plain_a = main._lean_once(q["question"], CTX[q["id"]], tokenizer, model, main.MAX_NEW_TOKENS)
        plain_d = main._lean_once(q["question"], CTX_D[q["id"]], tokenizer, model, main.MAX_NEW_TOKENS)
        r = main._lean_gated(q["question"], CTX_B[q["id"]], CORPUS, tokenizer, model, 0.0)
        rows.append({"id": q["id"], "domain": q["domain"], "type": q.get("question_type"), "gate": r["gate"],
                     "consolidated": r["consolidated"], "plain_a": plain_a, "plain_d": plain_d, "first": r["first"], "final": r["final"], "second": r.get("second", ""),
                     "seconds": time.time() - t})
        print(f"q{q['id']} {time.time() - t:.0f}s gate={r['gate']} consolidated={r['consolidated']}", flush=True)
        json.dump(rows, open(f"{OUT}/gated_rows.json", "w", encoding="utf-8"), indent=1)
    def judge(mode, key):
        os.environ["E2E_JUDGE_MODE"] = mode
        JJ = {"__name__": "j_" + mode}; sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; exec(src, JJ)
        v = JJ["judge_many"]([(QBY[r["id"]], r[key]) for r in rows])
        oks = [ok for ok, _ in v]
        dom = {}
        for r, ok in zip(rows, oks):
            dom.setdefault(r["domain"], []).append(ok)
        return sum(sum(x) / len(x) for x in dom.values()) / len(dom), oks, {d: sum(x) / len(x) for d, x in dom.items()}
    gated = [r for r in rows if r["consolidated"]]
    print(f"\ngate failed -> consolidated on {len(gated)}/{len(rows)} questions", flush=True)
    for mode in ["score", "strict"]:
        a0, o0, d0 = judge(mode, "plain_a"); a1, o1, d1 = judge(mode, "first"); a2, o2, d2 = judge(mode, "final")
        a3, o3, d3 = judge(mode, "plain_d")
        print(f"[{mode}] D corpus-only, edges order {100 * a3:.1f} {d3} | A->D flips {[(r['id'], int(x), int(y)) for r, x, y in zip(rows, o0, o3) if x != y]}", flush=True)
        print(f"[{mode}] A corpus-only {100 * a0:.1f} {d0} | B kb+corpus {100 * a1:.1f} {d1} | C consolidated {100 * a2:.1f} {d2}", flush=True)
        bytype = {}
        for r, x, y, z in zip(rows, o0, o1, o2):
            bytype.setdefault(r["type"] or "?", []).append((x, y, z))
        print(f"[{mode}] by question type (A/B/C % correct): " + " | ".join(
            f"{t} n={len(v)}: " + "/".join(f"{100 * sum(c[i] for c in v) / len(v):.0f}" for i in range(3)) for t, v in sorted(bytype.items())), flush=True)
        print(f"[{mode}] wrong in ALL of A/B/C (study these): {[r['id'] for r, x, y, z in zip(rows, o0, o1, o2) if not (x or y or z)]}", flush=True)
        print(f"[{mode}] A->B flips {[(r['id'], int(x), int(y)) for r, x, y in zip(rows, o0, o1) if x != y]} | "
              f"B->C flips {[(r['id'], int(x), int(y)) for r, x, y in zip(rows, o1, o2) if x != y]}", flush=True)
finally:
    save_zip()
    print("saved /kaggle/working/search_results.zip", flush=True)
