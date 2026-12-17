"""Paired context comparison under the V57 prompt: baseline contexts against candidate contexts."""
import argparse
import json
from pathlib import Path
import time

import evolve_v60 as ev


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    base_items = json.loads(args.baseline.read_text(encoding='utf-8'))
    cand = {i['id']: i for i in json.loads(args.candidate.read_text(encoding='utf-8'))}
    # The answer cache is keyed by variant name, so the baseline keeps "candidate" and the new contexts get "trial".
    items = [dict(i, contexts=dict(candidate=i['contexts']['candidate'], trial=cand[i['id']]['contexts']['candidate']))
             for i in base_items]
    for name in ('answers.jsonl', 'verdicts.jsonl'):
        if args.cache and not (out / name).exists():
            (out / name).write_text((args.cache / name).read_text(encoding='utf-8'), encoding='utf-8')
    ev.save(out / 'contexts.json', items)
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.JUDGE_OPTIONS['num_predict'] = 512
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    ev.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    started = time.monotonic()
    baseline = ev.evaluate(dict(system=ev.V57_PROMPT, variant='candidate'), items)
    ev.save(out / 'val_baseline.json', baseline)
    candidate = ev.evaluate(dict(system=ev.V57_PROMPT, variant='trial'), items)
    ev.save(out / 'val_candidate.json', candidate)
    scores = dict(baseline=baseline, candidate=candidate)
    report = dict(n=len(items),
                  wins=[i['id'] for i in items if candidate[i['id']]['score'] > baseline[i['id']]['score']],
                  losses=[i['id'] for i in items if candidate[i['id']]['score'] < baseline[i['id']]['score']],
                  means={k: sum(r['score'] for r in v.values()) / len(v) for k, v in scores.items()},
                  mean_tokens={k: sum(r['tokens'] for r in v.values()) / len(v) for k, v in scores.items()},
                  truncated={k: sum(r['truncated'] for r in v.values()) for k, v in scores.items()},
                  seconds=time.monotonic() - started,
                  limitation='Same-model local grading on public development questions; not a competition score.')
    ev.save(out / 'report.json', report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
