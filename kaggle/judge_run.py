# ===== Next Kaggle run: LLM-judge scoring + whole-conversation GEPA on Olmo-3.1-32B (2x T4) =====
# The notebook cell only does:  exec(open(glob.glob("/kaggle/input/**/kaggle/judge_run.py", recursive=True)[0]).read())
# Inputs: dataset "kaggle-dist" (corpus, models, base code) + dataset with kaggle_code_update.zip (this code).
import glob, os, shutil, subprocess, sys, time, zipfile, requests

TASK_MODEL = "olmo-3.1:32b-instruct"
REFLECTION_MODELS = ["qwen2.5:3b", "gemma3:4b", "phi4-mini", "llama3.2:3b"]
RESCORE_QUESTIONS = 20      # judge re-score of the candidate seeds (base / GEPA-lexical / MAP-Elites routes)
BUDGET = 260                # GEPA answers after the re-score
COMPONENTS = "system_prompt,research,continue,final"
WORK = "/kaggle/working/project"


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
# 1) base project (corpus, models) from the big dataset, then overlay the updated code
base = next(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
shutil.copytree(base, WORK, dirs_exist_ok=True)
update = glob.glob("/kaggle/input/**/kaggle_code_update.zip", recursive=True)
if os.path.isdir("/kaggle/working/patch"):  # pasted, checksummed payload (no dataset upload needed)
    shutil.copytree("/kaggle/working/patch", WORK, dirs_exist_ok=True)
elif update:
    zipfile.ZipFile(update[0]).extractall(WORK)
else:  # Kaggle unzipped the upload: copy its folders over the project
    root = os.path.dirname(os.path.dirname(glob.glob("/kaggle/input/**/kaggle/judge_run.py", recursive=True)[0]))
    shutil.copytree(root, WORK, dirs_exist_ok=True)
os.chdir(WORK)
if os.path.exists("patches/run_agent_block.py"):  # per-turn instructions in run_agent (agent_tools.py diff)
    src = open("submission/agent_tools.py", encoding="utf-8").read()
    a, b = src.index("def run_agent("), src.index("\n\n# ---- evidence-based routing")
    if "TURN_KEYS" not in src:
        src = src[:a] + open("patches/run_agent_block.py", encoding="utf-8").read() + src[b:]
        open("submission/agent_tools.py", "w", encoding="utf-8").write(src)
    print("run_agent patched:", "TURN_KEYS" in src, flush=True)
for mj in ["submission/embed_model/modules.json", "submission/rerank_model/modules.json"]:
    t = open(mj).read()
    for new, old in [("sentence_transformers.base.modules.transformer.Transformer", "sentence_transformers.models.Transformer"),
                     ("sentence_transformers.sentence_transformer.modules.pooling.Pooling", "sentence_transformers.models.Pooling"),
                     ("sentence_transformers.base.modules.normalize.Normalize", "sentence_transformers.models.Normalize")]:
        t = t.replace(new, old)
    open(mj, "w").write(t)
print("project ready; judge.py present:", os.path.exists("optimizer/judge.py"), flush=True)

# 2) Ollama on both GPUs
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

PY = f"PYTHONIOENCODING=utf-8 {sys.executable} -u -m"
FILTER = "| grep --line-buffered -v -i -E 'warn|Batches|it/s' | tee -a /kaggle/working/judge_run.log"
try:
    # 3) which seed wins under the judge?
    cands = "--prompt base=prompts/base_prompt.txt --prompt gepa_lexical=prompts/gepa_v3_best_lexical.txt"
    if os.path.exists("prompts/map_elites_routes.json"):
        cands += " --routes map_elites=prompts/map_elites_routes.json"
    sh(f"{PY} optimizer.rescore --task-model {TASK_MODEL} --questions {RESCORE_QUESTIONS} {cands} 2>&1 {FILTER}")
    # 4) whole-conversation GEPA under the judge, seeded with the winner
    seed = "prompts/best_seed.txt" if os.path.exists("prompts/best_seed.txt") else "prompts/base_prompt.txt"
    sh(f"{PY} optimizer.gepa_run --task-model {TASK_MODEL} --check-model {TASK_MODEL} "
       f"--reflection-models {','.join(REFLECTION_MODELS)} --budget {BUDGET} --metric judge "
       f"--components {COMPONENTS} --seed-prompt {seed} 2>&1 {FILTER}")
finally:
    out = "/kaggle/working/judge_run_results.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for folder in ["prompts", "results/gepa"]:
            for r, _, files in os.walk(folder):
                for f in files:
                    zf.write(os.path.join(r, f))
        for f in ["results/rescore.json", "submission/system_prompt.txt", "submission/instructions.json",
                  "/kaggle/working/judge_run.log", "/kaggle/working/ollama.log"]:
            if os.path.exists(f):
                zf.write(f, os.path.basename(f) if f.startswith("/") else f)
    print("\nsaved", out)
