"""Re-grade saved answers with the binary judge and measure that judge on known-verdict controls.

Controls (no generation): the reference against itself (CORRECT expected) and another question's
reference from the same family (INCORRECT expected). Saved answers are graded with two judge seeds
on the public questions to measure repeatability. Reports domain-balanced accuracy per comparison.
"""
from concurrent.futures import ThreadPoolExecutor
import json
import re
import time

import binary_judge as bj
import evolve_v60 as ev

OUT = ev.ROOT / 'results/evaluator_v2_20261014/binary'
R = ev.ROOT / 'results'
COMPARISONS = {  # name: (items file, baseline answers, candidate answers, baseline label, candidate label)
    'named_v65_vs_V57_public': (R / 'submission_identity_v65_20261013/contexts.json', R / 'submission_identity_v65_20261013/val_baseline.json',
                                R / 'submission_identity_v65_20261013/val_candidate.json', 'V57 contexts', 'v65 contexts'),
    'library_v64_vs_v62_pool64': (R / 'submission_breadth_v63_20261013/contexts_k8.json', R / 'submission_breadth_v63_20261013/val_baseline.json',
                                  R / 'submission_breadth_v63_20261013/val_candidate.json', 'v62 contexts', 'v64 contexts'),
    'complete_prompt_vs_V57_prompt_public': (R / 'answer_completeness_20261014/complete/contexts.json', R / 'answer_completeness_20261014/complete/val_baseline.json',
                                             R / 'answer_completeness_20261014/complete/val_candidate.json', 'V57 prompt', 'completeness prompt'),
    'budget4500_vs_9000_public': (R / 'answer_completeness_20261014/budget4500/contexts.json', R / 'answer_completeness_20261014/budget4500/val_baseline.json',
                                  R / 'answer_completeness_20261014/budget4500/val_candidate.json', '9k budget', '4.5k budget'),
}


def domain(item):
    d = item.get('domain') or ''
    if item['id'].startswith('sample_'):
        return 'DONES' if d == 'DONES' else 'AI'
    return 'DONES' if 'dones' in item['id'] or d == 'DONES' else 'AI'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    started = time.monotonic()
    pool = ev.read(R / 'v60/pool.json')
    families = {}
    for item in pool:
        families.setdefault(re.sub(r'[-_][0-9a-f_]+$', '', item['id']), []).append(item)
    controls = []
    for members in families.values():
        members = members[:8]
        for n, item in enumerate(members):
            controls.append((item, item['reference'], True))
            controls.append((item, members[(n + 1) % len(members)]['reference'], False))
    with ThreadPoolExecutor(ev.PARALLEL) as ex:
        graded = list(ex.map(lambda c: bj.grade(c[0]['question'], c[0]['reference'], c[1]), controls))
    report = dict(controls=dict(
        self=dict(n=sum(c[2] for c in controls), correct=sum(g['correct'] for c, g in zip(controls, graded) if c[2])),
        swap=dict(n=sum(not c[2] for c in controls), correct=sum(not g['correct'] for c, g in zip(controls, graded) if not c[2])),
        invalid=sum(g['invalid'] for g in graded)), comparisons={})
    ev.save(OUT / 'report.json', report)
    repeat_same = repeat_n = 0
    for name, (items_path, base_path, cand_path, base_label, cand_label) in COMPARISONS.items():
        items = {i['id']: i for i in ev.read(items_path)}
        sides = dict(baseline=ev.read(base_path), candidate=ev.read(cand_path))
        ids = [q for q in sides['baseline'] if q in sides['candidate'] and q in items]
        jobs = [(side, q) for side in sides for q in ids]

        def run(job):
            side, q = job
            answer = sides[side][q]['answer']
            first = bj.grade(items[q]['question'], items[q]['reference'], answer)
            again = bj.grade(items[q]['question'], items[q]['reference'], answer, seed=107) if q.startswith('sample_') else None
            return side, q, first, again
        with ThreadPoolExecutor(ev.PARALLEL) as ex:
            rows = list(ex.map(run, jobs))
        verdict = {side: {q: f['correct'] for s, q, f, _ in rows if s == side} for side in sides}
        repeat_n += sum(a is not None for *_, a in rows)
        repeat_same += sum(a is not None and a['correct'] == f['correct'] for _, _, f, a in rows)
        dom = {q: domain(items[q]) for q in ids}
        entry = dict(n=len(ids), labels=dict(baseline=base_label, candidate=cand_label),
                     wins=sorted(q for q in ids if verdict['candidate'][q] and not verdict['baseline'][q]),
                     losses=sorted(q for q in ids if verdict['baseline'][q] and not verdict['candidate'][q]),
                     invalid=sum(f['invalid'] for _, _, f, _ in rows))
        for side in sides:
            score, per_domain = bj.balanced(verdict[side], dom)
            entry[side] = dict(balanced=score, per_domain=per_domain, plain=sum(verdict[side].values()) / len(ids),
                               n_domain={d: sum(v == d for v in dom.values()) for d in set(dom.values())})
        report['comparisons'][name] = entry
        report['repeat'] = dict(n=repeat_n, same=repeat_same)
        report['seconds'] = time.monotonic() - started
        ev.save(OUT / 'report.json', report)
        print(name, json.dumps({k: entry[k] for k in ('n', 'wins', 'losses')}), {s: round(entry[s]['balanced'], 3) for s in sides}, flush=True)
    print(json.dumps(dict(controls=report['controls'], repeat=report['repeat']), indent=1), flush=True)


if __name__ == '__main__':
    main()
