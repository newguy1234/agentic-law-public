# ===== End-to-end A/B on Kaggle: organisers' Simple RAG vs our 51.43 package vs today's package =====
# Each package's own main.answer() runs unchanged over the 25 sample questions with a real PDF corpus_dir;
# generation is served by Ollama (olmo-3.1:32b-instruct) through e2e/ollama_shim.py. Then a binary
# correctness judge computes domain-balanced accuracy, like the leaderboard.
import glob, json, os, shutil, subprocess, sys, time, zipfile, requests

E2E = "/kaggle/working/patch/e2e"          # this payload
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
OUT = "/kaggle/working/e2e_out"; CORPUS = "/kaggle/working/corpus"; MODEL_DIR = "/kaggle/working/olmo_tokenizer"
OLLAMA_MODEL = "olmo-3.1:32b-instruct"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if not any(s in line for s in ("Warning", "warn(", "it/s]", "Batches")):
            print(line, end="", flush=True)
    return p.wait()


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
KIT = "https://raw.githubusercontent.com/jucls/IEEE-CIS-DSQA-Starter-Kit/main"  # public starter kit
for path, dst in [("sample/sample_qa.json", f"{E2E}/e2e_sample_qa.json"), ("02_rag/main.py", f"{E2E}/rag_main.py")]:
    open(dst, "wb").write(requests.get(f"{KIT}/{path}", timeout=60).content)

# ---- packages ---------------------------------------------------------------------------------------
def apply_patch(path, patch):
    """Line-level patch (difflib opcodes) against the dataset's copy, verified by md5 before and after."""
    import hashlib
    src = open(path, encoding="utf-8").read().replace("\r\n", "\n")
    assert hashlib.md5(src.encode()).hexdigest() == patch["base_md5"], f"unexpected base for {path}"
    lines = src.split("\n")
    for i1, i2, new in reversed(patch["ops"]):
        lines[i1:i2] = new
    out = "\n".join(lines)
    assert hashlib.md5(out.encode()).hexdigest() == patch["out_md5"], f"patch mismatch for {path}"
    open(path, "w", encoding="utf-8").write(out)


def make_pkg(name, overlay, remove=(), edits=None):
    dst = f"/kaggle/working/pkg_{name}"
    shutil.rmtree(dst, ignore_errors=True)
    shutil.copytree(BASE, dst)
    for f in remove:
        if os.path.exists(os.path.join(dst, f)):
            os.remove(os.path.join(dst, f))
    for f in os.listdir(overlay or "/nonexistent") if overlay else []:
        if f.endswith(".patch.json"):
            apply_patch(os.path.join(dst, f[:-len(".patch.json")]), json.load(open(os.path.join(overlay, f))))
        else:
            shutil.copy(os.path.join(overlay, f), os.path.join(dst, f))
    for f, pairs in (edits or {}).items():  # small constant edits (e.g. the lean variant)
        t = open(os.path.join(dst, f), encoding="utf-8").read()
        for old, new in pairs:
            assert old in t, (f, old)
            t = t.replace(old, new)
        open(os.path.join(dst, f), "w", encoding="utf-8").write(t)
    for mj in ["embed_model/modules.json", "rerank_model/modules.json"]:  # Kaggle's sentence-transformers is older
        p = os.path.join(dst, mj)
        t = open(p).read()
        for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                         ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                         ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
            t = t.replace(new, old)
        open(p, "w").write(t)
    return dst

# This run: ONLY the organisers' Simple RAG (the leaderboard calibration point). The v51 / v51_trim /
# v51_lean answers are reused from the previous version's output (attached as an input), then everything is
# re-judged with the strict rubric plus the judge calibration checks.
sh(f"{sys.executable} -m pip install -q docling==2.127.0 2>&1 | tail -2")
rag = "/kaggle/working/pkg_rag_base"
shutil.rmtree(rag, ignore_errors=True); os.makedirs(rag)
shutil.copy(f"{E2E}/rag_main.py", f"{rag}/main.py")
assert sh(f"cd {rag} && HF_HUB_OFFLINE=0 docling-tools models download layout -o ./docling_models") == 0
assert sh(f"cd {rag} && {sys.executable} -c \"from sentence_transformers import SentenceTransformer; "
          f"SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2').save('embed_model')\"") == 0
pkgs = {"rag_base": rag}
reused = 0
for f in glob.glob("/kaggle/input/**/answers_*.json", recursive=True):
    if os.path.basename(f) != "answers_rag_base.json":
        shutil.copy(f, OUT); reused += 1
for z in glob.glob("/kaggle/input/**/e2e_results.zip", recursive=True):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.startswith("answers_") and n != "answers_rag_base.json" and not os.path.exists(f"{OUT}/{n}"):
                zf.extract(n, OUT); reused += 1
print(f"reused answer files: {reused} -> {sorted(os.listdir(OUT))}", flush=True)
print("packages:", list(pkgs), flush=True)

# ---- corpus_dir: real PDFs (candidate sources + distractors) ------------------------------------------
os.makedirs(CORPUS, exist_ok=True)
got = 0
for i, d in enumerate(json.load(open(f"{E2E}/e2e_corpus_urls.json", encoding="utf-8"))):
    path = f"{CORPUS}/doc{i:03d}.pdf"
    try:
        r = requests.get(d["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0 (research evaluation)"})
        if r.content[:4] == b"%PDF":
            open(path, "wb").write(r.content); got += 1
    except Exception as e:
        print("skip", d["url"][:80], e)
    time.sleep(1)
print(f"corpus_dir: {got} PDFs", flush=True)

# ---- tokenizer of the real model (prompts are rendered with it) + Ollama ------------------------------
from huggingface_hub import snapshot_download
snapshot_download("allenai/Olmo-3.1-32B-Instruct", local_dir=MODEL_DIR,
                  allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*", "config.json", "generation_config.json"])
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OLLAMA_SCHED_SPREAD="1", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL="1", OLLAMA_FLASH_ATTENTION="1")
server = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        requests.get("http://localhost:11434/api/version"); break
    except Exception:
        time.sleep(2)
assert sh(f"ollama pull {OLLAMA_MODEL} 2>&1 | tail -1") == 0

# ---- run every package, then judge --------------------------------------------------------------------
try:
    for name, pdir in pkgs.items():
        sh(f"cd {pdir} && PYTHONIOENCODING=utf-8 {sys.executable} -u {E2E}/e2e_one.py {pdir} {CORPUS} {MODEL_DIR} "
           f"{E2E}/e2e_sample_qa.json {OUT}/answers_{name}.json {OLLAMA_MODEL} 2>&1 | tee -a /kaggle/working/e2e.log")
    sh(f"PYTHONIOENCODING=utf-8 {sys.executable} -u {E2E}/e2e_judge.py {E2E}/e2e_sample_qa.json {OUT} {OLLAMA_MODEL} --calibrate "
       f"2>&1 | tee -a /kaggle/working/e2e.log")
finally:
    with zipfile.ZipFile("/kaggle/working/e2e_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(f"{OUT}/*") + ["/kaggle/working/e2e.log"]:
            if os.path.exists(f):
                zf.write(f, os.path.basename(f))
    print("saved /kaggle/working/e2e_results.zip")
