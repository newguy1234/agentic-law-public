# ===== MAP-Elites on Olmo-3.1-32B using the 2x Tesla T4 (rival of the GEPA notebook) =====
import base64, glob, os, shutil, subprocess, sys, time, zipfile, zlib, requests

TASK_MODEL = "olmo-3.1:32b-instruct"
REFLECTION_MODELS = ["qwen2.5:3b", "gemma3:4b", "phi4-mini", "llama3.2:3b"]
BUDGET = 300
DATA = "/kaggle/input"
WORK = "/kaggle/working/project"
FILES = {}  # filled below: path -> base64(zlib(content))

def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()

sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
hit = glob.glob(f"{DATA}/**/optimizer/gepa_run.py", recursive=True)
if hit:
    shutil.copytree(os.path.dirname(os.path.dirname(hit[0])), WORK, dirs_exist_ok=True)
else:
    zipfile.ZipFile(glob.glob(f"{DATA}/**/kaggle_bundle.zip", recursive=True)[0]).extractall(WORK)
os.chdir(WORK)
for mj in ["submission/embed_model/modules.json", "submission/rerank_model/modules.json"]:
    t = open(mj).read()
    for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                     ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                     ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
        t = t.replace(new, old)
    open(mj, "w").write(t)
for path, blob in FILES.items():
    open(path, "wb").write(zlib.decompress(base64.b64decode(blob)))
    print("written", path)

sh(f"{sys.executable} -m pip install -q gepa rouge-score pymupdf openai")
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OLLAMA_SCHED_SPREAD="1", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="2", OLLAMA_NUM_PARALLEL="1", OLLAMA_FLASH_ATTENTION="1")
server = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/kaggle/working/ollama.log", "w"),
                          stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        print("ollama", requests.get("http://localhost:11434/api/version").json()); break
    except Exception:
        time.sleep(2)
for m in [TASK_MODEL] + REFLECTION_MODELS:
    print("pulling", m, flush=True)
    assert sh(f"ollama pull {m} 2>&1 | tail -1") == 0, m

try:
    sh(f"PYTHONIOENCODING=utf-8 {sys.executable} -u -m optimizer.map_elites_run --task-model {TASK_MODEL} "
       f"--reflection-models {','.join(REFLECTION_MODELS)} --budget {BUDGET} 2>&1 "
       f"| grep --line-buffered -v -i -E 'warn|Batches|it/s\]' | tee /kaggle/working/map_elites_run.log")
finally:
    out = "/kaggle/working/map_elites_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["prompts", "results/map_elites"]:
            for root, _, files in os.walk(folder):
                for f in files:
                    zf.write(os.path.join(root, f))
        for log in ["/kaggle/working/map_elites_run.log", "/kaggle/working/ollama.log"]:
            if os.path.exists(log):
                zf.write(log, os.path.basename(log))
    print("\nsaved", out)
