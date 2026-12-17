"""Print bench_eval answers of several packages side by side with the reference (for reading, not judging).

    python optimizer/bench_read.py --set scidqa60 --packages v84=dist/... v88=dist/... [--only-wrong v88] [--n 12]
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--packages', nargs='+', required=True)
    ap.add_argument('--only-wrong')
    ap.add_argument('--n', type=int, default=12)
    ap.add_argument('--chars', type=int, default=700)
    args = ap.parse_args()
    store = ev.Store(ROOT / f'results/bench_eval/{args.set}/answers.jsonl')
    res = json.loads((ROOT / f'results/bench_eval/{args.set}/results.json').read_text(encoding='utf-8'))
    pk = {}
    for spec in args.packages:
        name, pkg = spec.split('=', 1)
        system = (ROOT / pkg / 'system_prompt.txt').read_text(encoding='utf-8-sig').strip()
        cap = int(re.search(r'^MAX_NEW_TOKENS = (\d+)', (ROOT / pkg / 'main.py').read_text(encoding='utf-8-sig'), re.M).group(1))
        items = {it['id']: it for it in json.loads((E / name / f'contexts_{args.set}.json').read_text(encoding='utf-8'))}
        pk[name] = (system, cap, items)
    first = next(iter(pk.values()))[2]
    shown = 0
    for qid, it in first.items():
        if args.only_wrong and res[args.only_wrong]['per_question'].get(qid, 1):
            continue
        print(f'## {qid}\nQ: {" ".join(it["question"].split())[:400]}\nREF: {" ".join(it["reference"].split())[:args.chars]}')
        for name, (system, cap, items) in pk.items():
            ctx = items[qid]['contexts']['candidate']
            row = store.get(ev.digest('bench', system, qid, ctx, str(cap)))
            ok = res[name]['per_question'].get(qid)
            print(f'**{name}** [{"ok" if ok else "WRONG"}] {" ".join((row or {}).get("answer", "-").split())[:args.chars]}')
        print()
        shown += 1
        if shown >= args.n:
            break


if __name__ == '__main__':
    main()
