"""Paired answer check on fixed public named-paper retrieval controls."""
import json
from pathlib import Path
import time

import evolve_v60 as ev

OUT = ev.ROOT / 'results/submission_identity_20261013'


def main():
    items = json.loads((OUT / 'contexts.json').read_text(encoding='utf-8'))
    assert len(items) == 6
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    ev.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    started = time.monotonic()
    print('START baseline answers', flush=True)
    baseline = ev.evaluate(dict(system=ev.V57_PROMPT, variant='baseline'), items)
    ev.save(OUT / 'val_baseline.json', baseline)
    changed = [item for item in items if item['changed']]
    print(f'START candidate answers: {len(changed)} changed contexts', flush=True)
    candidate = ev.evaluate(dict(system=ev.V57_PROMPT, variant='candidate'), changed)
    candidate.update({i['id']:baseline[i['id']] for i in items if not i['changed']})
    ev.save(OUT / 'val_candidate.json', candidate)
    scores = dict(baseline=baseline, candidate=candidate)
    report = dict(n=len(items), changed_contexts=len(changed),
                  wins=sum(candidate[i['id']]['score'] > baseline[i['id']]['score'] for i in items),
                  losses=sum(candidate[i['id']]['score'] < baseline[i['id']]['score'] for i in items),
                  means={name:sum(r['score'] for r in results.values())/len(results) for name,results in scores.items()},
                  mean_tokens={name:sum(r['tokens'] for r in results.values())/len(results) for name,results in scores.items()},
                  truncated={name:sum(r['truncated'] for r in results.values()) for name,results in scores.items()},
                  seconds=time.monotonic()-started,
                  limitation='Six targeted public development examples, not an independent holdout or competition score.')
    ev.save(OUT / 'report.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
