# ===== Leaderboard anchors for the judge: zero-shot baseline (29.05) and today's GEPA submission (< 51.43) =====
# Same e2e setup as e2e_run.py (same 25 questions, same corpus URL list, OLMo-32B via the Ollama shim).
# Produces answers_zero_shot.json and answers_gepa_today.json (cached for judge regression tests), judges
# them with the strict rubric + calibration, and runs judge_regression over every answer set available.
import glob, json, os, shutil, subprocess, sys, time, zipfile, requests

E2E = "/kaggle/working/patch/e2e"
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
OUT = "/kaggle/working/e2e_out"; CORPUS = "/kaggle/working/corpus"; MODEL_DIR = "/kaggle/working/olmo_tokenizer"
OLLAMA_MODEL = "olmo-3.1:32b-instruct"
KIT = "https://raw.githubusercontent.com/jucls/IEEE-CIS-DSQA-Starter-Kit/main"
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if not any(s in line for s in ("Warning", "warn(", "it/s]", "Batches")):
            print(line, end="", flush=True)
    return p.wait()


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


for path, dst in [("sample/sample_qa.json", f"{E2E}/e2e_sample_qa.json"), ("01_zero_shot/main.py", f"{E2E}/zero_main.py")]:
    open(dst, "wb").write(requests.get(f"{KIT}/{path}", timeout=60).content)

# zero-shot: the organisers' baseline as published (no retrieval)
zs = "/kaggle/working/pkg_zero_shot"; shutil.rmtree(zs, ignore_errors=True); os.makedirs(zs)
shutil.copy(f"{E2E}/zero_main.py", f"{zs}/main.py")
# gepa_today: the GEPA submission rebuilt from the dataset code + patches
gp = "/kaggle/working/pkg_gepa_today"; shutil.rmtree(gp, ignore_errors=True); shutil.copytree(BASE, gp)
for f in os.listdir(f"{E2E}/gepa"):
    if f.endswith(".patch.json"):
        apply_patch(os.path.join(gp, f[:-len(".patch.json")]), json.load(open(f"{E2E}/gepa/{f}")))
    else:
        shutil.copy(f"{E2E}/gepa/{f}", f"{gp}/{f}")
for mj in ["embed_model/modules.json", "rerank_model/modules.json"]:  # Kaggle's sentence-transformers is older
    p = os.path.join(gp, mj); t = open(p).read()
    for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                     ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                     ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
        t = t.replace(new, old)
    open(p, "w").write(t)
print("gepa_today has instructions.json:", os.path.exists(f"{gp}/instructions.json"), flush=True)
pkgs = {"zero_shot": zs, "gepa_today": gp}

os.makedirs(CORPUS, exist_ok=True)
got = 0
for i, d in enumerate(json.load(open(f"{E2E}/e2e_corpus_urls.json", encoding="utf-8"))):
    try:
        r = requests.get(d["url"], timeout=60, headers={"User-Agent": "Mozilla/5.0 (research evaluation)"})
        if r.content[:4] == b"%PDF":
            open(f"{CORPUS}/doc{i:03d}.pdf", "wb").write(r.content); got += 1
    except Exception as e:
        print("skip", d["url"][:80], e)
    time.sleep(1)
print(f"corpus_dir: {got} PDFs", flush=True)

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

try:
    for name, pdir in pkgs.items():
        sh(f"cd {pdir} && PYTHONIOENCODING=utf-8 {sys.executable} -u {E2E}/e2e_one.py {pdir} {CORPUS} {MODEL_DIR} "
           f"{E2E}/e2e_sample_qa.json {OUT}/answers_{name}.json {OLLAMA_MODEL} 2>&1 | tee -a /kaggle/working/e2e.log")
    # previously cached answer sets (attached notebook outputs), so the order check covers every anchor
    for f in glob.glob("/kaggle/input/**/answers_*.json", recursive=True):
        if not os.path.exists(f"{OUT}/{os.path.basename(f)}"):
            shutil.copy(f, OUT)
    print("answer sets:", sorted(os.listdir(OUT)), flush=True)
    sh(f"PYTHONIOENCODING=utf-8 {sys.executable} -u {E2E}/e2e_judge.py {E2E}/e2e_sample_qa.json {OUT} {OLLAMA_MODEL} --calibrate "
       f"2>&1 | tee -a /kaggle/working/e2e.log")
finally:
    with zipfile.ZipFile("/kaggle/working/e2e_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for f in glob.glob(f"{OUT}/*") + ["/kaggle/working/e2e.log"]:
            if os.path.exists(f):
                zf.write(f, os.path.basename(f))
    print("saved /kaggle/working/e2e_results.zip")
