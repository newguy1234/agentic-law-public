"""Agreement of the routed judge vs the three-rubric ensemble with the 50 strict hand grades used to calibrate the
routed judge (results/atlas_kb/strict_grades_samples.json).

    python optimizer/judge_calibrate_ensemble.py
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    out = ROOT / 'results/judge_calibration'
    bj.VERDICTS = ev.Store(out / 'ensemble_verdicts.jsonl')
    grades = json.loads((ROOT / 'results/atlas_kb/strict_grades_samples.json').read_text(encoding='utf-8'))
    items = {i['id']: i for i in json.loads((E / 'prompt_ga_contexts_d1_p30.json').read_text(encoding='utf-8'))}
    answers = {'v71_current': json.loads((E / 'v71/candidate.json').read_text(encoding='utf-8')),
               'ga_9c3c5b3804': json.loads((ROOT / 'results/prompt_ga/runs/9c3c5b3804/results.json').read_text(encoding='utf-8'))}
    stats = {'routed': {}, 'ensemble': {}}
    unanimous = 0
    for system, labels in grades.items():
        if system not in answers:
            continue
        for qid, label in labels.items():
            a = answers[system].get(qid)
            if not a or qid not in items:
                continue
            it = items[qid]
            ans = re.sub(r'\s*\[D\d+\]', '', a['answer'])
            truth = int(label >= 1)
            vr = bj.grade_routed(it['question'], it['reference'], ans, it['domain'])
            ve = bj.grade_ensemble(it['question'], it['reference'], ans, it['domain'])
            unanimous += int(len(set(ve.get('votes', [0]))) == 1)
            for name, v in (('routed', vr), ('ensemble', ve)):
                d = stats[name].setdefault(it['domain'], [0, 0])
                d[0] += int(bool(v['correct']) == bool(truth))
                d[1] += 1
    for name, by in stats.items():
        tot = [sum(x[0] for x in by.values()), sum(x[1] for x in by.values())]
        print(f"{name:9} agree {tot[0]}/{tot[1]}  " + '  '.join(f"{d} {a}/{n}" for d, (a, n) in by.items()))
    print('ensemble unanimous verdicts:', unanimous)


if __name__ == '__main__':
    main()
