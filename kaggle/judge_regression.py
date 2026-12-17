"""Acceptance test for a (changed) judge, run against CACHED answers - nothing is regenerated.

    python judge_regression.py <questions.json> <cache_dir> <ollama_model> [--rubric judge_module.py]

<cache_dir> holds answers_<package>.json files (from e2e_one.py) and, optionally, the reference verdicts
e2e_report.json of the judge they were last graded with. The judge under test (e2e_judge.py's `verdict`,
or another module defining `verdict(question_dict, answer) -> (bool, reason)`) must pass:
  1. calibration: reference answers judged correct (~100%) and other questions' references judged
     incorrect (~0%);
  2. ranking: the organisers' Simple RAG (rag_base) above v51, as on the leaderboard (57.14 > 51.43);
and it reports its agreement with the cached verdicts, listing every flipped one for inspection.
"""

import glob
import importlib.util
import json
import os
import sys

qfile, cache, model = sys.argv[1:4]
rubric = sys.argv[sys.argv.index("--rubric") + 1] if "--rubric" in sys.argv else os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "e2e_judge.py")

# load the judge's verdict() without running its main block
src = open(rubric, encoding="utf-8").read().split("\ndef calibrate")[0]
ns = {"__name__": "judge_under_test"}
sys.argv = [rubric, qfile, cache, model]
exec(src, ns)
verdict, Q = ns["verdict"], ns["Q"]
judge_many = ns.get("judge_many") or (lambda pairs: [verdict(*qa) for qa in pairs])

qs = list(Q.values())
v = [ok for ok, _ in judge_many([(q, q["answer"]) for q in qs] + [(q, qs[(i + 7) % len(qs)]["answer"]) for i, q in enumerate(qs)])]
gold, wrong = v[:len(qs)], v[len(qs):]
cal_ok, cal_bad = sum(gold) / len(gold), sum(wrong) / len(wrong)

old = {}
if os.path.exists(os.path.join(cache, "e2e_report.json")):
    rep = json.load(open(os.path.join(cache, "e2e_report.json"), encoding="utf-8"))
    old = {name.removeprefix("pkg_"): {r["id"]: r["correct"] for r in v["rows"]} for name, v in rep.items() if not name.startswith("_")}

acc, flips, agree, total = {}, [], 0, 0
for f in sorted(glob.glob(os.path.join(cache, "answers_*.json"))):
    data = json.load(open(f, encoding="utf-8"))
    name, by_dom = data["package"].removeprefix("pkg_"), {}
    for r, (ok, why) in zip(data["results"], judge_many([(Q[r["id"]], r["answer"]) for r in data["results"]])):
        by_dom.setdefault(r["domain"], []).append(ok)
        if name in old and r["id"] in old[name]:
            total += 1
            if old[name][r["id"]] == ok:
                agree += 1
            else:
                flips.append(f"{name} q{r['id']}: {old[name][r['id']]} -> {ok} | {why[:160]}")
    acc[name] = sum(sum(v) / len(v) for v in by_dom.values()) / len(by_dom)

# leaderboard order of the anchors we have answers for: Simple RAG 57.14 > our 51.43 (v51) > GEPA submission
# (gepa_today, scored below 51.43) > zero-shot baseline 29.05
LEADERBOARD_ORDER = ["rag_base", "v51", "gepa_today", "zero_shot"]
present = [n for n in LEADERBOARD_ORDER if n in acc]
ranking_ok = len(present) >= 2 and all(acc[a] > acc[b] for a, b in zip(present, present[1:]))
print("leaderboard order check: " + " > ".join(f"{n} {100 * acc[n]:.1f}" for n in present))
passed = cal_ok >= 0.9 and cal_bad <= 0.1 and ranking_ok
print(f"calibration: references correct {100 * cal_ok:.0f}% (need >=90) | wrong references correct "
      f"{100 * cal_bad:.0f}% (need <=10)")
print("accuracy: " + " | ".join(f"{n} {100 * a:.1f}" for n, a in sorted(acc.items(), key=lambda x: -x[1])))
print(f"ranking matches the leaderboard: {'OK' if ranking_ok else 'FAIL'}")
if total:
    print(f"agreement with cached verdicts: {agree}/{total} ({100 * agree / total:.0f}%); flipped:")
    print("\n".join("  " + f for f in flips) or "  none")
print(f"JUDGE {'ACCEPTED' if passed else 'REJECTED'}")
json.dump({"calibration": {"references_correct": cal_ok, "wrong_correct": cal_bad}, "accuracy": acc,
           "ranking_ok": ranking_ok, "agreement": (agree / total) if total else None, "flips": flips,
           "accepted": passed, "rubric": rubric},
          open(os.path.join(cache, "judge_regression.json"), "w", encoding="utf-8"), indent=1)
sys.exit(0 if passed else 1)
