"""Test ensemble across benchmark families, cheapest tiers first.

Tier 1  requirements: held-out-source AUC of the requirement database and the requirement-list audit (seconds).
Tier 2  retrieval: required-fact coverage of a retrieval policy on every feature store, per benchmark family,
        domain-balanced (about a minute on CPU, no model calls). Policies: the packaged one, and evolved genomes
        from hh_search.py / hh_score.py summaries.
Tier 3  answers: binary-judged answers on a stratified sample via dev_eval.py (GPU); printed as a command, run only
        for a change that improves tier 2 without losing any family.

    python optimizer/suite.py --stores results/hh/features results/hh/features_accel --score results/hh/score/summary.json
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy as hp
import hh_score as hsc
from requirements import DB_PATH, load_predictor


def tier1():
    report = json.loads((DB_PATH.parent / 'build_report.json').read_text(encoding='utf-8'))
    from requirement_list import audit
    return dict(held_out_auc={s: {f: v['auc'] for f, v in d.items()} for s, d in report['held_out_auc'].items()}, audit=audit())


def tier2(stores, score_summary):
    predictor = load_predictor()
    policies = {'packaged': None}
    if score_summary:
        s = json.loads(Path(score_summary).read_text(encoding='utf-8'))
        for name in ('final_single', 'final_per_class'):
            if name in s:
                policies['score:' + name.split('_', 1)[1]] = {c: (np.asarray([g['weights'][f] for f in hsc.FEATURES]), g['cap'])
                                                              for c, g in s[name]['genome'].items()}
    table = defaultdict(dict)
    for store in stores:
        records, classes = hsc.load(store, predictor)
        for name, genome in policies.items():
            per_family = defaultdict(list)
            for r in records:
                if genome is None:
                    texts = hp.select(r, hp.PACKAGED)[0]
                else:
                    w, cap = genome.get(classes[r['id']], genome.get('all', next(iter(genome.values()))))
                    texts = hsc.pack(r, r['_keys'], r['_x'], w, cap)
                per_family[(r['family'], r['domain'])].append(hp.coverage(texts, r['_numbers'], r['_terms']))
            for (family, domain), values in per_family.items():
                table[f'{family} ({domain}, n={len(values)})'][name] = round(statistics.mean(values), 3)
    return dict(table)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stores', type=Path, nargs='+', required=True)
    ap.add_argument('--score', type=Path)
    ap.add_argument('--out', type=Path, default=Path('results/hh/suite_report.json'))
    args = ap.parse_args()
    report = dict(tier1=tier1(), tier2=tier2(args.stores, args.score),
                  tier3='python optimizer/dev_eval.py --binary-only --baseline <packaged contexts> --candidate <candidate contexts> --out <dir>')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding='utf-8')
    names = sorted({n for row in report['tier2'].values() for n in row})
    print('tier 2 required-fact coverage by family:')
    print(f"{'family':38s}" + ''.join(f'{n:>22s}' for n in names))
    for family, row in sorted(report['tier2'].items()):
        print(f'{family:38s}' + ''.join(f'{row.get(n, float("nan")):>22.3f}' for n in names))


if __name__ == '__main__':
    main()
