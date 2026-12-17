"""Print every approach's answer to the same question next to the reference, for reading (not judging).

    python optimizer/side_by_side.py --ids sample_11 sample_12 [--chars 900] [--out results/side_by_side.md]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import length_probe as lp

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'


def sources():
    out = {'v71 (long, 370 tok)': {k: v['answer'] for k, v in json.loads((E / 'v71/candidate.json').read_text(encoding='utf-8')).items()},
           'GA 9c3c (v82/v84)': {k: v['answer'] for k, v in json.loads((ROOT / 'results/prompt_ga/runs/9c3c5b3804/results.json').read_text(encoding='utf-8')).items()}}
    store = ev.Store(lp.OUT / 'answers.jsonl')
    items = json.loads((E / 'v85/contexts_samples25.json').read_text(encoding='utf-8')) + \
        json.loads((E / 'qasa40_compact_prune30.json').read_text(encoding='utf-8'))
    for name in ('w150', 'w100', 'w50'):
        d = {}
        for it in items:
            r = store.get(ev.digest('lp', lp.VARIANTS[name], it['id'], it['contexts']['candidate']))
            if r:
                d[it['id']] = r['answer']
        out[f'{name} (v85 ctx)'] = d
    return out, {it['id']: it for it in items}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ids', nargs='+', required=True)
    ap.add_argument('--chars', type=int, default=900)
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    src, items = sources()
    lines = []
    for qid in args.ids:
        it = items.get(qid)
        if not it:
            continue
        lines += [f'## {qid} [{it.get("domain", "AI")}]', f'Q: {" ".join(it["question"].split())[:600]}', '',
                  f'REF: {" ".join(it["reference"].split())[:args.chars]}', '']
        for name, d in src.items():
            if qid in d:
                lines += [f'**{name}** ({len(d[qid].split())} words): {" ".join(d[qid].split())[:args.chars]}', '']
    text = '\n'.join(lines)
    if args.out:
        args.out.write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()
