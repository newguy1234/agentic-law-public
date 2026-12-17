# ===== System-prompt search for the lean package (one LLM call per question) on Kaggle =====
# Retrieval does not depend on the system prompt, so every question's context is built ONCE with the
# package's own _build_context(); each candidate prompt then costs 25 generations (parallel on Ollama)
# + 25 fast-judge verdicts. Fitness = domain-balanced MEAN judge score (smooth), accuracy@0.7 reported.
# Round 1: hypothesis-driven seeds. Later rounds: the 32B rewrites the best prompts (crossover + mutation)
# from aggregate feedback only (scores per question type, answer length) - never the questions or
# references - and a leak guard rejects prompts that use question-specific vocabulary. The best prompt
# is re-checked with the strict reasoning judge at the end.
import glob, json, os, re, shutil, subprocess, sys, threading, time, zipfile, requests
from concurrent.futures import ThreadPoolExecutor

T_START = time.time()
DEADLINE_S = float(os.environ.get("SEARCH_HOURS", "6")) * 3600  # stop starting new candidates after this
E2E = "/kaggle/working/patch/e2e"
BASE = next(os.path.dirname(p) for p in glob.glob("/kaggle/input/**/submission/papers.db", recursive=True))
OUT = "/kaggle/working/search_out"; CORPUS = "/kaggle/working/corpus"; MODEL_DIR = "/kaggle/working/olmo_tokenizer"
OLLAMA_MODEL = "olmo-3.1:32b-instruct"; NUM_CTX = 12288; PAR = 3; MAX_NEW = 1024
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


with ThreadPoolExecutor(6) as ex:  # parallel: sequential with a 1 s pause took ~2 min
    got = sum(ex.map(fetch, enumerate(json.load(open(f"{E2E}/e2e_corpus_urls.json", encoding="utf-8")))))
print(f"corpus_dir: {got} PDFs", flush=True)
from huggingface_hub import snapshot_download
snapshot_download("allenai/Olmo-3.1-32B-Instruct", local_dir=MODEL_DIR,
                  allow_patterns=["tokenizer*", "special_tokens_map.json", "chat_template*", "config.json", "generation_config.json"])
sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OLLAMA_SCHED_SPREAD="1", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL=str(PAR), OLLAMA_FLASH_ATTENTION="1",
           OLLAMA_KV_CACHE_TYPE="q8_0")
subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        requests.get("http://localhost:11434/api/version"); break
    except Exception:
        time.sleep(2)
assert sh(f"ollama pull {OLLAMA_MODEL} 2>&1 | tail -1") == 0

# ---- contexts: built once with the package's own retrieval --------------------------------------------
sys.path.insert(0, E2E)
import ollama_shim
ollama_shim.install(OLLAMA_MODEL, num_ctx=NUM_CTX)
os.chdir(PKG); sys.path.insert(0, PKG)
import main
tokenizer, _ = main._load(MODEL_DIR)
t0 = time.time()
CTX = {q["id"]: main._build_context(q["question"], CORPUS, tokenizer) for q in QS}
print(f"contexts built in {time.time() - t0:.0f}s", flush=True)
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


# Racing: score a domain-balanced subset first; a candidate clearly behind the best stops there and its other
# questions are never generated (generation is the bottleneck, ~36 s per answer on the T4s).
RACE_N, RACE_MARGIN = 10, 0.12
_by_dom = {}
for q in QS:
    _by_dom.setdefault(q["domain"], []).append(q)
RACE = [q for grp in zip(*_by_dom.values()) for q in grp][:RACE_N]
REST = [q for q in QS if q not in RACE]


def _answer_and_score(system, qs):
    with ThreadPoolExecutor(PAR) as ex:
        answers = list(ex.map(lambda q: generate(system, f"Context:\n{CTX[q['id']]}\n\nQuestion: {q['question']}"), qs))
    verdicts = J["judge_many"]([(q, a) for q, a in zip(qs, answers)])
    return answers, [float(re.search(r"score ([\d.]+)", w).group(1)) if w.startswith("score") else 0.0 for _, w in verdicts]


def _dom_mean(qs, scores):
    dom = {}
    for q, s in zip(qs, scores):
        dom.setdefault(q["domain"], []).append(s)
    return sum(sum(v) / len(v) for v in dom.values()) / len(dom)


def evaluate(name, system):
    t = time.time()
    answers, scores = _answer_and_score(system, RACE)
    best = max((r["fitness"] for r in POP if not r.get("raced_out")), default=None)
    partial = _dom_mean(RACE, scores)
    if best is not None and partial < best - RACE_MARGIN:
        print(f"[{name}] raced out after {len(RACE)} questions: {partial:.3f} vs best {best:.3f} | {time.time() - t:.0f}s", flush=True)
        res = {"name": name, "system": system, "fitness": partial, "raced_out": True, "acc": None, "per_domain": {},
               "per_type": {}, "words": sum(len(a.split()) for a in answers) / len(answers), "gen_seconds": time.time() - t,
               "rows": [{"id": q["id"], "score": s, "answer": a} for q, s, a in zip(RACE, scores, answers)]}
        json.dump(res, open(f"{OUT}/cand_{name}.json", "w", encoding="utf-8"), indent=1)
        return res
    a2, s2 = _answer_and_score(system, REST)
    order = {q["id"]: i for i, q in enumerate(QS)}
    rows = sorted(zip(RACE + REST, scores + s2, answers + a2), key=lambda x: order[x[0]["id"]])
    scores, answers = [r[1] for r in rows], [r[2] for r in rows]
    gen_s = time.time() - t
    dom, typ = {}, {}
    for q, s in zip(QS, scores):
        dom.setdefault(q["domain"], []).append(s)
        typ.setdefault(q.get("question_type", "?"), []).append(s)
    fit = sum(sum(v) / len(v) for v in dom.values()) / len(dom)
    acc = sum(sum(x >= THRESH for x in v) / len(v) for v in dom.values()) / len(dom)
    res = {"name": name, "system": system, "fitness": fit, "acc": acc,
           "per_domain": {d: sum(v) / len(v) for d, v in dom.items()},
           "per_type": {k: round(sum(v) / len(v), 3) for k, v in typ.items()},
           "words": sum(len(a.split()) for a in answers) / len(answers), "gen_seconds": gen_s,
           "rows": [{"id": q["id"], "score": s, "answer": a} for q, s, a in zip(QS, scores, answers)]}
    json.dump(res, open(f"{OUT}/cand_{name}.json", "w", encoding="utf-8"), indent=1)
    print(f"[{name}] fitness {fit:.3f} | acc@{THRESH} {100 * acc:.1f} | " + " ".join(f"{d} {v:.2f}" for d, v in res["per_domain"].items())
          + f" | types {res['per_type']} | {res['words']:.0f} words | gen {gen_s:.0f}s | t+{(time.time() - T_START) / 60:.0f}m", flush=True)
    save_zip()
    return res


# ---- leak guard: no question-specific vocabulary in evolved prompts ------------------------------------
SEED_WORDS = set()
# distinctive terms: names / acronyms / numbers (capitalised mid-sentence, all caps, or with digits) and
# pairs of consecutive content words copied from a question
QWORDS = {w.lower() for q in QS for i, w in enumerate(re.findall(r"[A-Za-z0-9][\w\-]*", q["question"]))
          if (i > 0 and w[0].isupper()) or w.isupper() and len(w) > 1 or any(c.isdigit() for c in w)}
QPAIRS = {f"{a} {b}" for q in QS for a, b in zip(*[iter(re.findall(r"[a-z]{5,}", q["question"].lower()))] * 1,
                                                    re.findall(r"[a-z]{5,}", q["question"].lower())[1:])}


def leaks(text):
    low = text.lower()
    toks = set(re.findall(r"[a-z0-9][\w\-]*", low))
    words = re.findall(r"[a-z]{5,}", low)
    pairs = {f"{a} {b}" for a, b in zip(words, words[1:])}
    return sorted((toks & QWORDS) - SEED_WORDS) + sorted((pairs & QPAIRS) - SEED_PAIRS)


# ---- round 1: hypothesis-driven seeds -----------------------------------------------------------------
SEEDS = {
    "lean_current": main.LEAN_PROMPT,
    "simple_rag": "You are a scientific expert. Answer the following question as accurately and concisely as possible based on your knowledge.",
    "rag_complete": "You are a scientific expert. Answer the following question as accurately and completely as possible, using the context passages and your own expert knowledge.",
    "expert_knowledge": (
        "You are an expert on the IFMIF-DONES fusion neutron source and on AI research papers. Use the context passages "
        "as evidence and your own expert knowledge to fill gaps. Start with a one-sentence direct answer, then explain "
        "it fully: the key facts, exact numbers, units and names, and the reasoning or mechanism behind them. If the "
        "question rests on a wrong assumption, say so and correct it. Never refuse; give your best expert answer."),
    "by_type": (
        "You are a scientific expert answering questions about the IFMIF-DONES facility and about AI research. Use the "
        "context passages and your own knowledge. Begin with a direct answer in the first sentence. Then adapt to the "
        "question: for a fact, give the precise value or name with its units and context; for a cause, explain the "
        "mechanism step by step; for a comparison, contrast both sides on the same criteria and state which differs and "
        "why; for a procedure, list the steps in order; for a prediction, give the most likely outcome and the reasoning "
        "and assumptions behind it. Be complete but do not pad."),
    "reference_style": (
        "You are a domain expert writing a reference answer. Use the context passages and your own knowledge. Open with "
        "the key answer in bold in one sentence. Follow with two or three short paragraphs that explain the why and the "
        "how, including the specific numbers, units, names and conditions that support the answer, and any important "
        "caveat. Aim for about 150-250 words."),
    "context_first_complete": (
        "You are an expert on the IFMIF-DONES fusion neutron source and on AI research papers. Answer the question "
        "using the context passages. State the answer directly first, then a complete explanation with the exact "
        "numbers, units and names from the context, covering every part of the question. If the context is incomplete, "
        "add what an expert would know, without contradicting the context."),
    "structured": (
        "You are a scientific expert. Using the context passages and your expertise, answer in this structure: "
        "1) Answer: one or two sentences that directly answer the question. 2) Explanation: the supporting facts, "
        "numbers, units and mechanism. 3) Caveats: assumptions or conditions, only if they matter. Address every part "
        "of the question."),
}
SEED_WORDS = {w for s in SEEDS.values() for w in re.findall(r"[a-z0-9][\w\-]*", s.lower())}
SEED_PAIRS = {f"{a} {b}" for s in SEEDS.values() for a, b in zip(re.findall(r"[a-z]{5,}", s.lower()), re.findall(r"[a-z]{5,}", s.lower())[1:])}
POP = []
try:
    for name, system in SEEDS.items():
        if time.time() - T_START > DEADLINE_S:
            break
        POP.append(evaluate(name, system))

    # ---- rounds 2+: the 32B rewrites the best prompts (crossover + mutation), feedback is aggregate only ----
    META = """You improve system prompts for a question-answering assistant. The assistant (a 32B model) gets retrieved
context passages and a question about the IFMIF-DONES fusion facility or AI research papers, and is graded on whether
its answer matches an expert reference answer (key facts and conclusion).

Parent prompts with their scores (higher is better; per question type; average answer length):
{parents}

Write ONE new system prompt that combines the strengths of the parents and fixes their weakest question types.
Keep it general: do not mention any specific topic, paper, device or number. At most 130 words.
Output only the new system prompt text."""
    SEED_WORDS |= set(re.findall(r"[a-z0-9][\w\-]*", META.lower()))  # generic wording is not a leak
    rnd = 1
    while time.time() - T_START < DEADLINE_S:
        rnd += 1
        top = sorted([r for r in POP if not r.get("raced_out")], key=lambda r: -r["fitness"])[:3]
        pairs = [(top[0], top[1]), (top[0], top[2]), (top[1], top[2]), (top[0], None)]
        for k, (a, b) in enumerate(pairs):
            if time.time() - T_START > DEADLINE_S:
                break
            ps = [a] + ([b] if b else [])
            desc = "\n\n".join(f"PROMPT {i + 1} (score {p['fitness']:.3f}, types {p['per_type']}, {p['words']:.0f} words):\n{p['system']}"
                               for i, p in enumerate(ps))
            child = None
            for attempt in range(3):  # repair: re-ask if the child leaks, is too long or is empty
                c = generate("You are a careful prompt engineer.", META.format(parents=desc), max_new=400, temperature=0.7)
                c = c.strip().strip('"').strip()
                bad = leaks(c)
                if c and len(c.split()) <= 160 and not bad:
                    child = c; break
                print(f"  rejected child (attempt {attempt + 1}): words={len(c.split())} leaks={bad}", flush=True)
            if child:
                POP.append(evaluate(f"r{rnd}_c{k}", child))
        best = max((r for r in POP if not r.get("raced_out")), key=lambda r: r["fitness"])
        print(f"== after round {rnd}: best {best['name']} fitness {best['fitness']:.3f}", flush=True)

    # ---- final: leaderboard + strict re-check of the best and the baseline ---------------------------
    ranked = sorted(POP, key=lambda r: (not r.get("raced_out"), r["fitness"]), reverse=True)
    print("\n==== RANKING (fitness = domain-balanced mean judge score) ====")
    for r in ranked:
        print(f"{r['fitness']:.3f} " + ("raced out" if r.get("raced_out") else f"acc {100 * r['acc']:.1f}") + f" words {r['words']:.0f}  {r['name']}")
    best = ranked[0]
    open(f"{OUT}/best_prompt.txt", "w", encoding="utf-8").write(best["system"])
    print("\nBEST PROMPT:\n" + best["system"], flush=True)
    os.environ["E2E_JUDGE_MODE"] = "strict"
    J2 = {"__name__": "judge2"}; sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; exec(src, J2)
    for r in [best] + [x for x in POP if x["name"] in ("lean_current", "simple_rag") and x is not best and not x.get("raced_out")]:
        v = J2["judge_many"]([(QBY[row["id"]], row["answer"]) for row in r["rows"]])
        dom = {}
        for row, (ok, _) in zip(r["rows"], v):
            dom.setdefault(QBY[row["id"]]["domain"], []).append(ok)
        strict = sum(sum(x) / len(x) for x in dom.values()) / len(dom)
        r["strict_acc"] = strict
        print(f"STRICT re-check {r['name']}: {100 * strict:.1f}", flush=True)
    json.dump([{k: v for k, v in r.items() if k != "rows"} for r in ranked], open(f"{OUT}/ranking.json", "w", encoding="utf-8"), indent=1)
finally:
    save_zip()
    print("saved /kaggle/working/search_results.zip", flush=True)
