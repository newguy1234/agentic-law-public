# ===== Judge-only run: the fast score judge (1 token, logprobs, cached, parallel) on the CACHED answers =====
# Nothing is regenerated. Scores every cached answer set + the calibration pairs once with OLMo-32B, sweeps the
# correct/incorrect threshold, and accepts the first threshold that passes calibration and the leaderboard order,
# preferring the one that agrees most with the strict reasoning judge's verdicts (cached e2e_report.json).
import glob, json, os, re, shutil, subprocess, sys, time, zipfile, requests

E2E = "/kaggle/working/patch/e2e"
OUT = "/kaggle/working/judge_out"; OLLAMA_MODEL = "olmo-3.1:32b-instruct"
KIT = "https://raw.githubusercontent.com/jucls/IEEE-CIS-DSQA-Starter-Kit/main"
WORKERS = 4
os.makedirs(OUT, exist_ok=True)


def sh(cmd):
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


QFILE = f"{E2E}/e2e_sample_qa.json"
open(QFILE, "wb").write(requests.get(f"{KIT}/sample/sample_qa.json", timeout=60).content)

# cached answer sets and the newest strict-judge report, from attached notebook outputs
reports = []
for f in glob.glob("/kaggle/input/**/answers_*.json", recursive=True):
    shutil.copy(f, OUT)
for f in glob.glob("/kaggle/input/**/e2e_report.json", recursive=True):
    reports.append(f)
for z in glob.glob("/kaggle/input/**/e2e_results.zip", recursive=True):
    with zipfile.ZipFile(z) as zf:
        for n in zf.namelist():
            if n.startswith("answers_") and not os.path.exists(f"{OUT}/{n}"):
                zf.extract(n, OUT)
            if n == "e2e_report.json":
                zf.extract(n, f"/kaggle/working/rep_{len(reports)}"); reports.append(f"/kaggle/working/rep_{len(reports)}/{n}")
print("answer sets:", sorted(os.listdir(OUT)), "| strict reports:", reports, flush=True)
strict = {}  # package -> {qid: correct}; the report covering the most packages wins
for f in reports:
    rep = json.load(open(f, encoding="utf-8"))
    cand = {k.removeprefix("pkg_"): {r["id"]: r["correct"] for r in v["rows"]} for k, v in rep.items() if not k.startswith("_")}
    if len(cand) > len(strict):
        strict = cand

sh("apt-get -qq update && apt-get -qq install -y zstd pciutils lshw > /dev/null")
sh("curl -fsSL https://ollama.com/install.sh | sh")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0,1", OLLAMA_SCHED_SPREAD="1", OLLAMA_KEEP_ALIVE="-1",
           OLLAMA_MAX_LOADED_MODELS="1", OLLAMA_NUM_PARALLEL=str(WORKERS), OLLAMA_FLASH_ATTENTION="1")
subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/kaggle/working/ollama.log", "w"), stderr=subprocess.STDOUT)
for _ in range(60):
    try:
        requests.get("http://localhost:11434/api/version"); break
    except Exception:
        time.sleep(2)
assert sh(f"ollama pull {OLLAMA_MODEL} 2>&1 | tail -1") == 0

# load the judge (score mode) and score everything once; later thresholds are free
os.environ.update(E2E_JUDGE_MODE="score", E2E_JUDGE_WORKERS=str(WORKERS), E2E_JUDGE_CACHE=f"{OUT}/judge_cache.json")
src = open(f"{E2E}/e2e_judge.py", encoding="utf-8").read().split("\ndef calibrate")[0]
sys.argv = ["judge", QFILE, OUT, OLLAMA_MODEL]; ns = {"__name__": "judge"}; exec(src, ns)
Q, judge_many = ns["Q"], ns["judge_many"]
qs = list(Q.values())
t0 = time.time()
sc = lambda res: [float(re.search(r"score ([\d.]+)", w).group(1)) if w.startswith("score") else 0.0 for _, w in res]
gold = sc(judge_many([(q, q["answer"]) for q in qs]))
wrong = sc(judge_many([(q, qs[(i + 7) % len(qs)]["answer"]) for i, q in enumerate(qs)]))
sets = {}
for f in sorted(glob.glob(f"{OUT}/answers_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    sets[d["package"].removeprefix("pkg_")] = [(r["id"], r["domain"], s) for r, s in
                          zip(d["results"], sc(judge_many([(Q[r["id"]], r["answer"]) for r in d["results"]])))]
print(f"scored {2 * len(qs) + sum(map(len, sets.values()))} verdicts in {time.time() - t0:.0f}s", flush=True)
print("reference-as-answer scores:", [round(s, 2) for s in gold])
print("wrong-reference scores:   ", [round(s, 2) for s in wrong])

ORDER = [n for n in ["rag_base", "v51", "gepa_today", "zero_shot"] if n in sets]
rows = []
for th in [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]:
    acc = {}
    for name, rs in sets.items():
        dom = {}
        for _, d, s in rs:
            dom.setdefault(d, []).append(s >= th)
        acc[name] = sum(sum(v) / len(v) for v in dom.values()) / len(dom)
    agree = [(s >= th) == strict[n][i] for n, rs in sets.items() if n in strict for i, _, s in rs if i in strict[n]]
    cal_ok, cal_bad = sum(s >= th for s in gold) / len(qs), sum(s >= th for s in wrong) / len(qs)
    order_ok = all(acc[a] > acc[b] for a, b in zip(ORDER, ORDER[1:]))
    passed = cal_ok >= 0.9 and cal_bad <= 0.1 and order_ok
    rows.append({"threshold": th, "passed": passed, "cal_ok": cal_ok, "cal_bad": cal_bad, "order_ok": order_ok,
                 "agree_strict": sum(agree) / len(agree) if agree else None, "acc": acc})
    ag = f"{100 * rows[-1]['agree_strict']:.0f}%" if agree else "n/a"
    print(f"th {th:.2f} {'PASS' if passed else 'fail'} | refs {100 * cal_ok:.0f}% wrong {100 * cal_bad:.0f}% | "
          f"order {'ok' if order_ok else 'BAD'} | agree w/ strict {ag} | "
          + " ".join(f"{n} {100 * a:.1f}" for n, a in sorted(acc.items(), key=lambda x: -x[1])), flush=True)
ok = [r for r in rows if r["passed"]]
best = max(ok, key=lambda r: (r["agree_strict"] or 0, -abs(r["threshold"] - 0.7))) if ok else None
print(f"FAST JUDGE {'ACCEPTED at threshold ' + str(best['threshold']) if best else 'REJECTED at every threshold'}", flush=True)
json.dump({"sweep": rows, "best": best, "gold": gold, "wrong": wrong, "scores": sets},
          open(f"{OUT}/fast_judge_report.json", "w", encoding="utf-8"), indent=1)
with zipfile.ZipFile("/kaggle/working/judge_results.zip", "w", zipfile.ZIP_DEFLATED) as zf:
    for f in glob.glob(f"{OUT}/*"):
        zf.write(f, os.path.basename(f))
print("saved /kaggle/working/judge_results.zip")
