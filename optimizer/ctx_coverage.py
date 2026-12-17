"""Generation-free retrieval comparison: share of each reference's key facts (numbers + rarity-weighted terms,
hh_policy) present in the context, for two or more context folders on the same question set. Term rarity uses the
document frequency of the FIRST folder so all folders are scored on the same targets.

    python optimizer/ctx_coverage.py --set samples25 --folders v100 v104
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
_W = re.compile(r'[a-z][a-z0-9\-]{2,}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--folders', nargs='+', required=True)
    args = ap.parse_args()
    runs = {f: {it['id']: it for it in json.loads((E / f / f'contexts_{args.set}.json').read_text(encoding='utf-8'))}
            for f in args.folders}
    base = runs[args.folders[0]]
    df = Counter()
    for it in base.values():
        df.update(set(_W.findall(it['contexts']['candidate'].lower())))
    cov = {f: {} for f in args.folders}
    for qid, it in base.items():
        nums, terms = hh_policy.targets(it, df, len(base))
        for f in args.folders:
            if qid in runs[f]:
                cov[f][qid] = hh_policy.coverage([runs[f][qid]['contexts']['candidate']], nums, terms)
    for f in args.folders:
        vals = list(cov[f].values())
        by = {}
        for qid, v in cov[f].items():
            by.setdefault(base[qid].get('domain', 'AI'), []).append(v)
        print(f, 'mean ctx_cov', round(sum(vals) / len(vals), 3), {d: round(sum(v) / len(v), 3) for d, v in by.items()},
              'tokens', round(sum(runs[f][q].get('context_tokens', 0) for q in cov[f]) / len(cov[f])))
    if len(args.folders) >= 2:
        a, b = args.folders[:2]
        diffs = sorted(((cov[b][q] - cov[a][q], q) for q in cov[a] if q in cov[b]))
        print('largest losses', [(q, round(d, 2)) for d, q in diffs[:5]])
        print('largest gains', [(q, round(d, 2)) for d, q in diffs[-5:]])
        print('better', sum(d > 0.02 for d, _ in diffs), 'worse', sum(d < -0.02 for d, _ in diffs), 'of', len(diffs))


if __name__ == '__main__':
    main()
