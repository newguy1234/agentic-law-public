"""Evidence-depth loss check: are answers worse when the key evidence sits deeper in the prompt context?

For each dev question (190: samples25, dones, spiqaB60, scidqa60) the v156-style context is split into passages
("[D123] title" headers). The evidence passage is the one holding the most reference content words that are not
already in the question; depth = its start offset / context length (0 = first, 1 = last). Verdicts and reference
coverage come from the failure map. Only questions whose evidence is present (coverage >= 0.5, evidence passage with
>= 2 reference-only words) are compared, so retrieval failures do not pose as depth effects.

    python optimizer/depth_check.py
"""
import json
import math
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTX = ROOT / "results/evaluator_v2_20261014/ctx_olmorr_base"
FAILMAP = ROOT / "results/lora/failmap/failmap.json"
OUT = ROOT / "results/depth_check.json"
STOP = set("""the a an and or of to in on for with by from as at is are was were be been being this that these those it its
which what how why when where who whom whose does do did can could would should may might will shall not no than then
there their they them we our you your he she his her into over under about between such also only both each other
more most less least very using used use based paper study work authors approach method methods result results""".split())
WORD = re.compile(r"[a-z0-9][a-z0-9\-\.]*[a-z0-9]|[a-z0-9]")
HEAD = re.compile(r"(?m)^\[D\d+\]")


def words(text):
    return {w for w in WORD.findall(text.lower()) if len(w) >= 3 and w not in STOP}


def wilson(k, n, z=1.96):
    if not n:
        return float("nan"), float("nan")
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (c - h), 100 * (c + h)


def evidence_depth(context, question, reference):
    target = words(reference) - words(question)
    starts = [m.start() for m in HEAD.finditer(context)] or [0]
    if starts[0] != 0:
        starts = [0] + starts
    best, where, n_pass = 0, None, len(starts)
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else len(context)
        hit = len(target & words(context[s:e]))
        if hit > best:
            best, where = hit, (s, i)
    if where is None:
        return None
    return dict(depth=where[0] / max(1, len(context)), rank=where[1], n_passages=n_pass, hits=best,
                target=len(target), chars=len(context))


def main():
    fm = {r["id"]: r for r in json.loads(FAILMAP.read_text(encoding="utf-8"))}
    rows = []
    for f in sorted(CTX.glob("contexts_*.json")):
        for it in json.loads(f.read_text(encoding="utf-8")):
            r = fm.get(it["id"])
            if r is None:
                continue
            ev = evidence_depth(it["contexts"]["candidate"], r["question"], r["reference"])
            rows.append(dict(id=r["id"], set=r["set"], domain=r["domain"], ok=bool(r["ok"]), coverage=r["coverage"],
                             cls=r["cls"], **(ev or {})))
    OUT.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    use = [r for r in rows if r.get("depth") is not None and r["coverage"] >= 0.5 and r["hits"] >= 2]
    print(f"questions {len(rows)}, evidence present and located {len(use)}")
    bins = [(0, 1 / 3, "front third"), (1 / 3, 2 / 3, "middle third"), (2 / 3, 1.01, "back third")]
    for dom in ("all", "AI", "DONES"):
        sub = [r for r in use if dom == "all" or r["domain"] == dom]
        print(f"\n{dom}: n={len(sub)}")
        for lo, hi, name in bins:
            b = [r for r in sub if lo <= r["depth"] < hi]
            k = sum(r["ok"] for r in b)
            a, z = wilson(k, len(b))
            print(f"  {name:13s} {k:3d}/{len(b):3d} = {100 * k / max(1, len(b)):5.1f}%  95% CI [{a:5.1f}, {z:5.1f}]")
        right = [r["depth"] for r in sub if r["ok"]]
        wrong = [r["depth"] for r in sub if not r["ok"]]
        if right and wrong:
            obs = sum(wrong) / len(wrong) - sum(right) / len(right)
            pool, rnd, ext = right + wrong, random.Random(0), 0
            for _ in range(20000):
                rnd.shuffle(pool)
                w, g = pool[:len(wrong)], pool[len(wrong):]
                ext += abs(sum(w) / len(w) - sum(g) / len(g)) >= abs(obs)
            print(f"  mean depth right {sum(right) / len(right):.3f}, wrong {sum(wrong) / len(wrong):.3f}, "
                  f"diff {obs:+.3f}, permutation p = {ext / 20000:.3f}")
    print("\nwrong answers with evidence in the middle third:")
    for r in use:
        if not r["ok"] and 1 / 3 <= r["depth"] < 2 / 3:
            print(f"  {r['id']:28s} depth {r['depth']:.2f} rank {r['rank']}/{r['n_passages']} cov {r['coverage']:.2f} {r['cls']}")


if __name__ == "__main__":
    main()
