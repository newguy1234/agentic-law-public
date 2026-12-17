"""Answer-graded comparison of V62 contexts against open library retrieval (V64).

Uses the CPU-built contexts in contexts_k8.json; only the answer model touches
the GPU. Public samples are graded first, then the other pool families.
"""
import json
import time

import evolve_v60 as ev

OUT = ev.ROOT / 'results/submission_breadth_v63_20261013'
BASE, CAND = 'v62', 'v63_k8'


def summarise(items, baseline, candidate):
    rows = {}
    for item in items:
        if item['id'] not in baseline:
            continue
        b, c = baseline[item['id']]['score'], candidate[item['id']]['score']
        for name in (item['family'], 'all'):
            row = rows.setdefault(name, dict(n=0, v62=0.0, v64=0.0, wins=[], losses=[]))
            row['n'] += 1
            row['v62'] += b
            row['v64'] += c
            if c != b:
                row['wins' if c > b else 'losses'].append(item['id'])
    for row in rows.values():
        row['v62'] /= row['n']
        row['v64'] /= row['n']
    return rows


def main():
    items = [dict(r, domain=r['family']) for r in json.loads((OUT / 'contexts_k8.json').read_text(encoding='utf-8'))
             if r['contexts']]
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    ev.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    started = time.monotonic()
    baseline, candidate = {}, {}
    stages = ([i for i in items if i['family'] == 'sample'], [i for i in items if i['family'] != 'sample'])
    for stage in stages:
        baseline.update(ev.evaluate(dict(system=ev.V57_PROMPT, variant=BASE), stage))
        changed = [i for i in stage if i['contexts'][BASE] != i['contexts'][CAND]]
        candidate.update(ev.evaluate(dict(system=ev.V57_PROMPT, variant=CAND), changed))
        candidate.update({i['id']: baseline[i['id']] for i in stage if i['contexts'][BASE] == i['contexts'][CAND]})
        ev.save(OUT / 'val_baseline.json', baseline)
        ev.save(OUT / 'val_candidate.json', candidate)
        report = dict(families=summarise(items, baseline, candidate),
                      mean_tokens=dict(v62=sum(r['tokens'] for r in baseline.values()) / len(baseline),
                                       v64=sum(r['tokens'] for r in candidate.values()) / len(candidate)),
                      truncated=dict(v62=sum(r['truncated'] for r in baseline.values()),
                                     v64=sum(r['truncated'] for r in candidate.values())),
                      seconds=time.monotonic() - started,
                      limitation='Same-model local grading on development questions; not a competition score.')
        ev.save(OUT / 'answer_report.json', report)
        print(json.dumps(report, indent=1), flush=True)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
