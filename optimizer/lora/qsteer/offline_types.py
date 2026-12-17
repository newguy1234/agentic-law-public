"""Offline test of question-conditioned steering (CAST-style "steer only these question types") on judged dev runs.

For every AI dev question the routed judge's verdict exists for base and for each steering run. Per question type
(answer_intent.intent, paper set, visual, multi-part) it reports net gains vs base, then an honest estimate:
choose per type on a random half of the questions (steer the type only if the run beat base there), score the
choice on the other half; 2,000 random halves. Null: the same with type labels shuffled.

    python optimizer/lora/qsteer/offline_types.py
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
L = ROOT / 'results/lora'
sys.path.insert(0, str(ROOT / 'dist/submission_v156_v153_tableskip_candidate'))
from answer_intent import demand, intent  # noqa: E402
import re  # noqa: E402

VIS = re.compile(r"\b(fig(?:ure)?s?\.?|graph|plot|curve|chart|diagram|table)\b", re.I)
RUNS = ['steer_rt_m0.25', 'steer_rt_m0.5', 'steer_rt_m1', 'steer_cv_m0.5', 'steer_r2cv_m0.5']


def question(row):
    u = row['messages'][1]['content']
    return u.split('Question: ', 1)[1].split('\n\nContext:', 1)[0] if u.startswith('Question: ') else \
        u.split('\n\nQuestion: ', 1)[-1].split('\n\n')[0]


def main():
    rows = {json.loads(l)['id']: json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')}
    ai = [k for k, r in rows.items() if 'Stop as soon as the question is answered' in r['messages'][0]['content']]
    v = {name: json.load(open(L / f'dev_answers_{name}.routed.judged.json', encoding='utf-8')) for name in ['base'] + RUNS}
    ids = [k for k in ai if all(k in v[n] for n in v)]
    ok = {n: {k: bool(v[n][k]['ok']) for k in ids} for n in v}
    q = {k: question(rows[k]) for k in ids}
    feats = {
        'intent': {k: intent(q[k]) or 'other' for k in ids},
        'set': {k: k.split('_')[0] for k in ids},
        'visual': {k: 'visual' if VIS.search(q[k]) else 'text' for k in ids},
        'parts': {k: 'multi' if demand(q[k]) > 1 else 'single' for k in ids},
    }
    print(f'{len(ids)} AI dev questions; base correct {sum(ok["base"].values())}')
    for n in RUNS:
        g = sum(ok[n][k] and not ok['base'][k] for k in ids); lo = sum(ok['base'][k] and not ok[n][k] for k in ids)
        print(f'  {n:16s} correct {sum(ok[n].values())}  (+{g} / -{lo})')
    for fname, f in feats.items():
        print(f'\n== by {fname}')
        groups = defaultdict(list)
        for k in ids:
            groups[f[k]].append(k)
        for gname, ks in sorted(groups.items(), key=lambda x: -len(x[1])):
            cells = []
            for n in RUNS:
                net = sum(ok[n][k] for k in ks) - sum(ok['base'][k] for k in ks)
                cells.append(f'{net:+d}')
            print(f'  {gname:10s} n={len(ks):3d} base {sum(ok["base"][k] for k in ks):3d}  ' + ' '.join(f'{c:>4s}' for c in cells))
    print('\n== honest estimate: pick per type on half A, score on half B (net correct on B vs base; mean over 2000 halves)')
    rng = random.Random(0)
    for fname, f in feats.items():
        for n in RUNS:
            real, null = [], []
            for _ in range(2000):
                ks = ids[:]
                rng.shuffle(ks)
                A, B = ks[:len(ks) // 2], ks[len(ks) // 2:]
                for lab, out in ((f, real), (None, null)):
                    if lab is None:  # shuffled labels
                        vals = [f[k] for k in ids]
                        rng.shuffle(vals)
                        lab = dict(zip(ids, vals))
                    on = {t for t in set(lab.values())
                          if sum(ok[n][k] - ok['base'][k] for k in A if lab[k] == t) > 0}
                    out.append(sum(ok[n][k] - ok['base'][k] for k in B if lab[k] in on))
            always = sum(ok[n][k] - ok['base'][k] for k in ids) / 2
            m = sum(real) / len(real)
            p = sum(r <= 0 for r in real) / len(real)
            print(f'  {fname:7s} {n:16s} typed {m:+.2f}  shuffled {sum(null) / len(null):+.2f}  always-steer {always:+.1f}  '
                  f'P(typed<=0) {p:.2f}')


if __name__ == '__main__':
    main()
