"""Bounded prompt-only comparison on frozen V57 contexts, with a held-out gate.

Keeps the overnight training pool and caches untouched. The local quantized
model and self-judge provide a proxy, not a competition score.
"""
import collections
import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import evolve_v60 as ev

OUT = ev.ROOT / 'results/submission_deadline_20261013'


def subset(pool, split, n):
    buckets = collections.defaultdict(list)
    for item in pool:
        if item['split'] == split:
            buckets[item['domain']].append(item)
    rng = random.Random(20261013)
    for rows in buckets.values():
        rows.sort(key=lambda row: row['id'])
        rng.shuffle(rows)
    selected = []
    while len(selected) < n and any(buckets.values()):
        for domain in sorted(buckets):
            if buckets[domain] and len(selected) < n:
                selected.append(buckets[domain].pop())
    return selected


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.out.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    ev.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    state = ev.read(ev.GA / 'state.json')
    winner = (next(c for c in state['candidates'] if c['id'] == args.candidate) if args.candidate else
              max(state['candidates'], key=lambda c: c['fitness']))
    candidates = {'baseline': dict(system=ev.V57_PROMPT, variant='v57'),
                  'candidate': dict(system=winner['system'], variant='v57')}
    (OUT / 'candidate_prompt.txt').write_text(winner['system'], encoding='utf-8')
    pool = ev.load_pool()
    sets = {split: subset(pool, split, 12) for split in ('val', 'holdout')}
    manifest = dict(candidate_id=winner['id'], original_training_variant=winner['variant'],
                    tested_variant='v57', options=ev.ANSWER_OPTIONS, model=ev.MODEL,
                    selection='12 per split, deterministic domain-balanced sampling; seed 20261013',
                    ids={s: [i['id'] for i in rows] for s, rows in sets.items()},
                    pool_sha256=hashlib.sha256((ev.OUT / 'pool.json').read_bytes()).hexdigest(),
                    limitation='Local quantized-model self-judging; frozen contexts; not a competition score.')
    ev.save(OUT / 'manifest.json', manifest)
    report = dict(manifest=manifest, results={})
    started = time.monotonic()
    for split, items in sets.items():
        scores = {}
        for name, genome in candidates.items():
            print(f'START {split} {name}: {len(items)} questions', flush=True)
            result = ev.evaluate(genome, items)
            ev.save(OUT / f'{split}_{name}.json', result)
            scores[name] = result
            print(f'DONE {split} {name}: fitness={ev.fitness(result, items):.4f} elapsed={time.monotonic()-started:.1f}s', flush=True)
        b, c = scores['baseline'], scores['candidate']
        summary = dict(n=len(items),
                       wins=sum(c[i['id']]['score'] > b[i['id']]['score'] for i in items),
                       losses=sum(c[i['id']]['score'] < b[i['id']]['score'] for i in items),
                       mean_score={name: sum(r['score'] for r in res.values()) / len(res) for name,res in scores.items()},
                       mean_tokens={name: sum(r['tokens'] for r in res.values()) / len(res) for name,res in scores.items()},
                       truncated={name: sum(r['truncated'] for r in res.values()) for name,res in scores.items()},
                       by_domain={domain: {name: sum(res[i['id']]['score'] for i in items if i['domain']==domain) /
                                   sum(i['domain']==domain for i in items) for name,res in scores.items()}
                                  for domain in sorted({i['domain'] for i in items})})
        report['results'][split] = summary
        ev.save(OUT / 'report.json', report)
        print(json.dumps(dict(split=split, **summary)), flush=True)
        # Do not use holdout to tune or rescue a prompt that already lost validation.
        if split == 'val' and (summary['wins'] <= summary['losses'] or summary['truncated']['candidate']):
            report['decision'] = 'retain_v57_validation_not_won'
            break
    else:
        holdout = report['results']['holdout']
        report['decision'] = ('candidate_proxy_pass' if holdout['wins'] > holdout['losses']
            and not holdout['truncated']['candidate']
            and all(s['candidate'] >= s['baseline'] for s in holdout['by_domain'].values())
            else 'retain_v57_holdout_not_won')
    report['seconds'] = time.monotonic() - started
    ev.save(OUT / 'report.json', report)
    print('DECISION ' + report['decision'], flush=True)


if __name__ == '__main__':
    main()
