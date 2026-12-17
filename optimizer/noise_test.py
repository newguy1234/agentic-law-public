"""Repeat-run noise of the local answer evaluation: regenerate the baseline answers with identical prompt, context
and options (fresh cache), grade them, and count verdict flips against the cached baseline.

    python optimizer/noise_test.py --contexts results/evaluator_v2_20261014/v66_all110_contexts.json --out results/evaluator_v2_20261014/noise
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_judge as bj
import evolve_v60 as ev


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contexts', type=Path, required=True)
    ap.add_argument('--baseline', type=Path, default=Path('results/evaluator_v2_20261014/concise/baseline.json'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--run', default='rerun1')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    store = ev.Store(args.out / f'answers_{args.run}.jsonl')
    bj.VERDICTS = ev.Store(ev.ROOT / 'results/evaluator_v2_20261014/store/binary.jsonl')
    options = dict(ev.ANSWER_OPTIONS, num_predict=2048)
    items = json.loads(args.contexts.read_text(encoding='utf-8'))
    base = json.loads(args.baseline.read_text(encoding='utf-8'))

    def run(item):
        prompt = ev.chatml(ev.V57_PROMPT, ev.user_message(item['question'], item['contexts']['candidate']))
        key = ev.digest(args.run, prompt)
        row = store.get(key)
        if row is None:
            result = ev.generate(prompt, options)
            row = dict(key=key, id=item['id'], answer=result.get('response', '').strip(), tokens=result.get('eval_count', 0))
            store.put(row)
        v = bj.grade(item['question'], item['reference'], row['answer'])
        return item['id'], dict(binary=float(v['correct']), same_text=row['answer'] == base[item['id']]['answer'],
                                domain='DONES' if item.get('domain') == 'DONES' else 'AI')
    with ThreadPoolExecutor(ev.PARALLEL) as pool:
        rerun = dict(pool.map(run, items))
    dom = {q: r['domain'] for q, r in rerun.items()}
    a, _ = bj.balanced({q: base[q]['binary'] for q in rerun}, dom)
    b, per = bj.balanced({q: r['binary'] for q, r in rerun.items()}, dom)
    report = dict(n=len(rerun), identical_answer_text=sum(r['same_text'] for r in rerun.values()),
                  baseline_balanced=a, rerun_balanced=b, rerun_per_domain=per,
                  flips_up=[q for q in rerun if rerun[q]['binary'] > base[q]['binary']],
                  flips_down=[q for q in rerun if rerun[q]['binary'] < base[q]['binary']])
    (args.out / f'report_{args.run}.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    print(json.dumps({k: (len(v) if isinstance(v, list) else v) for k, v in report.items()}, indent=1))


if __name__ == '__main__':
    main()
