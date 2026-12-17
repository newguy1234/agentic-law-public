"""Paired prompt comparison on frozen contexts: V57 prompt against a candidate prompt file."""
import argparse
import json
from pathlib import Path
import time

import evolve_v60 as ev


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--contexts', type=Path, required=True, help='contexts.json with a "candidate" context per question')
    ap.add_argument('--prompt', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--cache', type=Path, help='directory whose answers.jsonl/verdicts.jsonl seed the caches')
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    items = json.loads(args.contexts.read_text(encoding='utf-8'))
    for name in ('answers.jsonl', 'verdicts.jsonl'):
        if args.cache and not (out / name).exists():
            rows = [line for line in (args.cache / name).read_text(encoding='utf-8').splitlines()
                    if line.strip() and 'judge output invalid' not in line]
            (out / name).write_text('\n'.join(rows) + '\n', encoding='utf-8')
    ev.save(out / 'contexts.json', items)
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.JUDGE_OPTIONS['num_predict'] = 512  # 320 truncated some verdicts into invalid JSON
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    ev.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    prompt = args.prompt.read_text(encoding='utf-8-sig').strip()
    started = time.monotonic()
    baseline = ev.evaluate(dict(system=ev.V57_PROMPT, variant='candidate'), items)
    ev.save(out / 'val_baseline.json', baseline)
    candidate = ev.evaluate(dict(system=prompt, variant='candidate'), items)
    ev.save(out / 'val_candidate.json', candidate)
    scores = dict(baseline=baseline, candidate=candidate)
    report = dict(n=len(items), prompt_chars=len(prompt),
                  wins=[i['id'] for i in items if candidate[i['id']]['score'] > baseline[i['id']]['score']],
                  losses=[i['id'] for i in items if candidate[i['id']]['score'] < baseline[i['id']]['score']],
                  means={k: sum(r['score'] for r in v.values()) / len(v) for k, v in scores.items()},
                  mean_tokens={k: sum(r['tokens'] for r in v.values()) / len(v) for k, v in scores.items()},
                  truncated={k: sum(r['truncated'] for r in v.values()) for k, v in scores.items()},
                  invalid_verdicts={k: sum(r.get('errors') == 'judge output invalid' for r in v.values()) for k, v in scores.items()},
                  seconds=time.monotonic() - started,
                  limitation='Same-model local grading on public development questions; not a competition score.')
    ev.save(out / 'report.json', report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
