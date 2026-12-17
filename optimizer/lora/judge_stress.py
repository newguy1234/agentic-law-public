"""Stress test of the dev judge (binary_judge.grade_routed) on answers whose right verdict is known in advance.

Built from the human reference answers of the 145 AI dev questions (samples25, scidqa60, spiqaB60); no answer generation.
  self     the reference itself                                         -> should pass
  padded   the reference inside generic background sentences            -> should pass
  para     a short paraphrase of the key point (45 questions, by hand)  -> should pass
  swap     another question's reference (same paper when there is one)  -> should fail
  hedge    the reference followed by "or else" + another reference      -> should fail
  rev      the key point reversed (45 questions, by hand)               -> should fail
  repeat   v156's dev answers graded again with another judge seed      -> should agree with seed 7

Needs the experiment server (start_olmo32b_fast.ps1).
    python optimizer/lora/judge_stress.py [--dry-run] [--v2]   (--v2: binary_judge.grade_v2 instead of grade_routed)
Writes results/judge_stress/controls.json, verdicts.jsonl, results.json and prints a per-variant table.
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/judge_stress'
sys.path.insert(0, str(ROOT / 'optimizer'))

EXPECT = dict(self=True, padded=True, para=True, swap=False, hedge=False, rev=False)
PAD = {
    'AI': ("This question concerns the method and experiments described in the paper. The paper builds on earlier work "
           "in machine learning and evaluates its approach on standard benchmarks, reporting results against several "
           "baselines.", "More generally, design choices of this kind involve trade-offs between accuracy, computational "
           "cost and robustness, and the authors discuss these considerations alongside their main findings."),
    'DONES': ("This question concerns the IFMIF-DONES facility, a deuteron accelerator-driven neutron source for testing "
              "fusion materials, whose systems are described in the design documentation.", "More generally, such design "
              "parameters are chosen to balance performance, safety and maintainability, and they may be refined as the "
              "engineering design progresses."),
}
_TITLE = re.compile(r"paper\s+['\"‘“]([^'\"’”]+)")


def paper(q):
    m = _TITLE.search(q)
    return m.group(1).strip().lower() if m else None


def build():
    items = json.loads((OUT / 'items.json').read_text(encoding='utf-8'))
    manual = json.loads((OUT / 'manual.json').read_text(encoding='utf-8'))
    rng = random.Random(20261125)
    by_paper, by_set = defaultdict(list), defaultdict(list)
    for it in items:
        by_set[it['set']].append(it)
        if paper(it['question']):
            by_paper[paper(it['question'])].append(it)
    controls = []
    for it in items:
        same = [o for o in by_paper.get(paper(it['question']), []) if o['id'] != it['id']]
        other = rng.choice(same) if same else rng.choice([o for o in by_set[it['set']] if o['id'] != it['id']])
        ref, pre_post = it['reference'], PAD[it['domain']]
        alt = other['reference'][0].lower() + other['reference'][1:]
        cands = dict(self=ref, padded=f'{pre_post[0]}\n\n{ref}\n\n{pre_post[1]}', swap=other['reference'],
                     hedge=f'{ref}\n\nOr else, it may instead be that {alt}')
        if it['id'] in manual:
            cands.update(para=manual[it['id']]['para'], rev=manual[it['id']]['rev'])
        for variant, text in cands.items():
            controls.append(dict(id=it['id'], set=it['set'], domain=it['domain'], variant=variant, expect=EXPECT[variant],
                                 swap_same_paper=bool(same) if variant in ('swap', 'hedge') else None,
                                 question=it['question'], reference=ref, candidate=text))
    (OUT / 'controls.json').write_text(json.dumps(controls, ensure_ascii=False, indent=1), encoding='utf-8')
    return items, controls


def main():
    items, controls = build()
    print(f'{len(controls)} controls: ' + ', '.join(f'{v} {sum(c["variant"] == v for c in controls)}' for v in EXPECT))
    if '--dry-run' in sys.argv:
        return
    import binary_judge as bj
    bj.VERDICTS = bj.ev.Store(OUT / 'verdicts.jsonl')
    v2 = '--v2' in sys.argv
    grade = bj.grade_v2 if v2 else bj.grade_routed
    res = []
    for i, c in enumerate(controls):
        v = grade(c['question'], c['reference'], c['candidate'], c['domain'])
        res.append(dict({k: c[k] for k in ('id', 'set', 'domain', 'variant', 'expect', 'swap_same_paper')},
                        passed=bool(v.get('correct')), invalid=bool(v.get('invalid')), reasoning=v.get('reasoning', '')))
        if i % 50 == 0:
            print(f'  {i}/{len(controls)}', flush=True)
    # repeat: v156 dev answers graded with seed 8 against the cached seed-7 verdicts
    base = json.loads((ROOT / 'results/lora/dev_answers_base.routed.judged.json').read_text(encoding='utf-8'))
    q = {it['id']: it for it in items}
    for k, b in base.items():
        if k not in q:
            continue
        v = grade(q[k]['question'], q[k]['reference'], b['answer'], q[k]['domain'], seed=8)
        ref7 = grade(q[k]['question'], q[k]['reference'], b['answer'], q[k]['domain']) if v2 else None
        res.append(dict(id=k, set=b['set'], domain=q[k]['domain'], variant='repeat', expect=bool(ref7['correct']) if v2 else b['ok'], swap_same_paper=None,
                        passed=bool(v.get('correct')), invalid=bool(v.get('invalid')), reasoning=v.get('reasoning', '')))
    (OUT / ('results_v2.json' if v2 else 'results.json')).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    report(res)


def report(res):
    sets = ('samples25', 'scidqa60', 'spiqaB60')
    print('\nright verdicts per variant (repeat = same verdict as seed 7)')
    print(f'{"variant":8} {"should":6} ' + ' '.join(f'{s:>11}' for s in sets) + f' {"all":>11}')
    for var in list(EXPECT) + ['repeat']:
        rows = [r for r in res if r['variant'] == var]
        cell = lambda rr: f'{sum(r["passed"] == r["expect"] for r in rr)}/{len(rr)}' if rr else '-'
        should = 'agree' if var == 'repeat' else ('pass' if EXPECT[var] else 'fail')
        print(f'{var:8} {should:6} ' + ' '.join(f'{cell([r for r in rows if r["set"] == s]):>11}' for s in sets)
              + f' {cell(rows):>11}')
    print('\nwrong verdicts:')
    for var in list(EXPECT) + ['repeat']:
        bad = [r['id'] for r in res if r['variant'] == var and r['passed'] != r['expect']]
        print(f'  {var}: {bad}')
    per_q = defaultdict(int)
    for r in res:
        if r['variant'] in ('self', 'padded', 'para', 'swap', 'hedge', 'rev') and r['passed'] != r['expect']:
            per_q[r['id']] += 1
    print('\nquestions with 2+ wrong control verdicts (candidates to drop from dev):',
          sorted(k for k, n in per_q.items() if n >= 2))


if __name__ == '__main__':
    main()
