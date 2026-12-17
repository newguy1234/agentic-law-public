"""Hallucination diagnostic: numbers in an answer that do not appear in the context it was given (and are not in the
question, and are not simple derived values). Reports per set how often answers carry unsupported numbers and the
judged accuracy of answers with vs without them.

    python optimizer/unsupported_numbers.py
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
_NUM = re.compile(r'(?<![\w.])\d+(?:[.,]\d+)*')


def nums(text):
    out = set()
    for m in _NUM.finditer(text):
        s = m.group(0).replace(',', '')
        try:
            v = float(s)
        except ValueError:
            continue
        if v.is_integer() and v < 10:   # small counts, list numbers, years handled below
            continue
        if 1900 <= v <= 2100 and v.is_integer():
            continue
        out.add(v)
    return out


def unsupported(answer, context, question):
    have = nums(context) | nums(question)
    bad = []
    for v in nums(answer):
        if any(abs(v - h) <= 0.005 * max(abs(v), 1) for h in have):
            continue
        bad.append(v)
    return bad


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    runs = [('samples25', 'results_base_n184_n207.json', 'n207', 'v100'),
            ('dones', 'results_base_n184_n207.json', 'n207', 'v100'),
            ('spiqaB60', 'results_v93base_derive.json', 'v93base', 'v93'),
            ('scidqa60', 'results_v93base_derive.json', 'v93base', 'v93')]
    rows = []
    for s, f, arm, ctx in runs:
        r = json.loads((ROOT / 'results/package_eval' / s / f).read_text(encoding='utf-8'))[arm]['answers']
        items = {x['id']: x for x in json.loads((E / ctx / f'contexts_{s}.json').read_text(encoding='utf-8'))}
        n = {True: [0, 0], False: [0, 0]}
        for k, a in r.items():
            it = items[k]
            bad = unsupported(a['answer'], it['contexts']['candidate'], it['question'])
            n[bool(bad)][0] += 1
            n[bool(bad)][1] += a['ok']
            rows.append(dict(set=s, id=k, ok=a['ok'], unsupported=bad, answer=a['answer']))
        acc = lambda c: f"{c[1]}/{c[0]} = {c[1] / c[0]:.2f}" if c[0] else '-'
        print(f'{s:10} with unsupported numbers: {acc(n[True]):16} without: {acc(n[False])}')
    (ROOT / 'results/unsupported_numbers.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')


if __name__ == '__main__':
    main()
