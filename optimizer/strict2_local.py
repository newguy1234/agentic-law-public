"""strict vs strict2 judge on cached local answers (7B judge): which verdicts flip, and reference calibration.

    python optimizer/strict2_local.py <sample_qa.json> [variant=A]
"""
import json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
qfile, variant = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "A")
full = open(ROOT / "kaggle" / "e2e_judge.py", encoding="utf-8").read()
src = full.split("\ndef calibrate")[0]
cal = "\ndef calibrate" + full.split("\ndef calibrate")[1].split("\nreport = ")[0]
ans = json.load(open(ROOT / "results" / "local_ab" / f"answers_{variant}.json", encoding="utf-8"))
res = {}
for mode in ["strict", "strict2"]:
    os.environ.update(E2E_JUDGE_MODE=mode, E2E_JUDGE_THRESHOLD="0.7", E2E_JUDGE_WORKERS="1",
                      E2E_JUDGE_CACHE=str(ROOT / "results" / "local_ab" / "judge_cache.json"))
    sys.argv = ["j", qfile, str(ROOT / "results" / "local_ab"), os.environ.get("LOCAL_MODEL", "olmo-3:7b-instruct")]
    J = {"__name__": "j"}
    exec(src + cal, J)
    qs = list(J["Q"].values())
    res[mode] = {str(q["id"]): ok for q, (ok, _) in zip(qs, J["judge_many"]([(q, ans.get(str(q["id"]), "")) for q in qs]))}
    print(f"{mode}: {sum(res[mode].values())}/{len(qs)} correct", flush=True)
flips = [(i, int(res["strict"][i]), int(res["strict2"][i])) for i in res["strict"] if res["strict"][i] != res["strict2"][i]]
print("flips (id, strict, strict2):", flips, flush=True)
J["calibrate"]()  # strict2 must still accept references (~100) and reject wrong ones (~0)
