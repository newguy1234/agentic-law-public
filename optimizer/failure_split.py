"""Where are points lost? For a package's graded answers on bench_eval sets, split wrong answers into
  retrieval  - the context holds under half of the reference's key facts (numbers + rarity-weighted terms);
  usage      - the context holds them, the answer does not;
  judgement  - both hold them, still judged wrong (reasoning/framing).
Also reports whether the named paper made it into the context at all.

    python optimizer/failure_split.py --pkg v88 --sets spiqaB60 scidqa60
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import hh_policy

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
_W = re.compile(r'[a-z][a-z\-]{3,}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pkg', default='v88')
    ap.add_argument('--sets', nargs='+', default=['spiqaB60', 'scidqa60'])
    args = ap.parse_args()
    for s in args.sets:
        items = json.loads((E / args.pkg / f'contexts_{s}.json').read_text(encoding='utf-8'))
        res = json.loads((ROOT / f'results/bench_eval/{s}/results.json').read_text(encoding='utf-8'))[args.pkg]['per_question']
        answers = {}
        for line in (ROOT / f'results/bench_eval/{s}/answers.jsonl').read_text(encoding='utf-8').splitlines():
            r = json.loads(line)
            answers.setdefault(r['id'], []).append(r)
        df = Counter()
        for it in items:
            df.update(set(_W.findall(it['contexts']['candidate'].lower())))
        cls, cov = Counter(), {'correct': [], 'wrong': []}
        named_missing = 0
        for it in items:
            ok = res.get(it['id'])
            if ok is None:
                continue
            ctx = it['contexts']['candidate']
            nums, terms = hh_policy.targets(it, df, len(items))
            c = hh_policy.coverage([ctx], nums, terms)
            title = re.search(r"In the paper '([^']+)'", it['question'])
            in_ctx = bool(title) and title.group(1).lower()[:40] in ctx.lower()
            cov['correct' if ok else 'wrong'].append(c)
            if ok:
                continue
            named_missing += int(bool(title) and not in_ctx)
            a = min(answers.get(it['id'], [{}]), key=lambda r: r.get('tokens', 1e9)).get('answer', '')
            ca = hh_policy.coverage([a], nums, terms)
            cls['retrieval' if c < 0.5 else 'usage' if ca < 0.6 * c else 'judgement'] += 1
        mean = lambda v: round(sum(v) / max(1, len(v)), 3)
        print(f"{s} {args.pkg}: wrong {sum(cls.values())}/{len(res)}; classes {dict(cls)}; named paper title absent from "
              f"context in {named_missing} wrong; context coverage correct {mean(cov['correct'])} vs wrong {mean(cov['wrong'])}")


if __name__ == '__main__':
    main()
