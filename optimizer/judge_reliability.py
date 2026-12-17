"""Stress the local graders on controls with known verdicts and on repeat grading.

Controls built from the pool, no generation needed:
  self   - the reference answer graded against itself            -> expected 1
  swap   - another question's reference (same family)            -> expected 0
Repeat: real saved answers graded twice with different judge seeds -> should agree.
Runs the existing holistic judge (evolve_v60.JUDGE_RULE) and the reference-point judge.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time

import evolve_v60 as ev
import point_judge as pj


def holistic(question, reference, candidate, seed):
    store = holistic.store
    key = ev.digest('holistic', ev.JUDGE_RULE, question, reference, candidate, str(seed))
    row = store.get(key)
    if row is None:
        data = json.dumps(dict(question=question, reference=reference[:3500], candidate=candidate[:4000]), ensure_ascii=False)
        value, invalid = None, True
        for attempt in range(2):
            result = ev.generate(ev.chatml(ev.JUDGE_RULE, data), dict(ev.JUDGE_OPTIONS, seed=seed + attempt, num_predict=512), fmt='json')
            try:
                value = float(json.loads(result['response']).get('score'))
                if value in (0.0, 0.5, 1.0):
                    invalid = False
                    break
            except Exception:
                value = None
        row = dict(key=key, score=0.0 if invalid else value, invalid=invalid)
        store.put(row)
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--controls', type=int, default=48)
    ap.add_argument('--answers', type=Path, nargs='+', required=True, help='val_*.json files of saved answers for repeat grading')
    ap.add_argument('--items', type=Path, required=True, help='contexts.json holding question and reference for those answers')
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    holistic.store = ev.Store(out / 'holistic.jsonl')
    pj.POINTS = ev.Store(out / 'points.jsonl')
    pj.GRADES = ev.Store(out / 'grades.jsonl')
    pool = ev.read(ev.ROOT / 'results/v60/pool.json')
    families = {}
    for item in pool:
        families.setdefault(re.sub(r'[-_][0-9a-f_]+$', '', item['id']), []).append(item)
    per_family = max(2, args.controls // len(families))
    jobs = []
    for name, members in sorted(families.items()):
        members = members[:per_family]
        for n, item in enumerate(members):
            other = members[(n + 1) % len(members)]
            jobs.append(dict(kind='self', id=item['id'], question=item['question'], reference=item['reference'],
                             candidate=item['reference'], expected=1.0))
            jobs.append(dict(kind='swap', id=item['id'], question=item['question'], reference=item['reference'],
                             candidate=other['reference'], expected=0.0))
    items = {i['id']: i for i in ev.read(args.items)}
    for path in args.answers:
        for qid, row in ev.read(path).items():
            if qid in items and row.get('answer'):
                jobs.append(dict(kind='repeat', id=f'{path.parent.name}/{path.stem}/{qid}', question=items[qid]['question'],
                                 reference=items[qid]['reference'], candidate=row['answer'], expected=None))
    started = time.monotonic()

    def run(job):
        h = [holistic(job['question'], job['reference'], job['candidate'], seed) for seed in (7, 107)]
        p = [pj.grade(job['question'], job['reference'], job['candidate'], seed) for seed in (7, 107)]
        return dict(kind=job['kind'], id=job['id'], expected=job['expected'],
                    holistic=[r['score'] for r in h], holistic_invalid=[r['invalid'] for r in h],
                    point=[r['score'] for r in p], coverage=[r['coverage'] for r in p], point_invalid=[r['invalid'] for r in p])

    with ThreadPoolExecutor(ev.PARALLEL) as executor:
        rows = list(executor.map(run, jobs))
    ev.save(out / 'rows.json', rows)
    report = {}
    for judge in ('holistic', 'point'):
        r = {}
        for kind in ('self', 'swap'):
            sel = [x for x in rows if x['kind'] == kind]
            r[kind] = dict(n=len(sel), correct=sum(x[judge][0] == x['expected'] for x in sel),
                           mean=sum(x[judge][0] for x in sel) / len(sel))
        rep = [x for x in rows if x['kind'] == 'repeat']
        r['repeat'] = dict(n=len(rep), same=sum(x[judge][0] == x[judge][1] for x in rep),
                           mean_abs_diff=sum(abs(x[judge][0] - x[judge][1]) for x in rep) / max(1, len(rep)),
                           mean=sum(x[judge][0] for x in rep) / max(1, len(rep)))
        r['invalid'] = sum(sum(x[judge + '_invalid']) for x in rows)
        report[judge] = r
    rep = [x for x in rows if x['kind'] == 'repeat']
    report['coverage_repeat_mean_abs_diff'] = sum(abs(x['coverage'][0] - x['coverage'][1]) for x in rep) / max(1, len(rep))
    report['judges_agree_on_repeat'] = sum(x['holistic'][0] == x['point'][0] for x in rep)
    report['seconds'] = time.monotonic() - started
    ev.save(out / 'report.json', report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
