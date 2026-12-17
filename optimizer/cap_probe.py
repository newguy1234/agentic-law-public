"""Would a hard MAX_NEW_TOKENS cap lose answers? Truncate the cached length-probe answers of one variant at N tokens
(as generate() would) and re-grade with the routed judge.

    python optimizer/cap_probe.py --variant w100 --caps 120 160 200
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj
import length_probe as lp

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--variant', default='w100')
    ap.add_argument('--caps', type=int, nargs='+', default=[120, 160, 200])
    args = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct')
    answers = ev.Store(lp.OUT / 'answers.jsonl')
    bj.VERDICTS = ev.Store(lp.OUT / 'verdicts.jsonl')
    items = json.loads((lp.E / 'v85/contexts_samples25.json').read_text(encoding='utf-8'))
    items += json.loads((lp.E / 'qasa40_compact_prune30.json').read_text(encoding='utf-8'))
    system = lp.VARIANTS[args.variant]
    rows = []
    for it in items:
        it.setdefault('domain', 'AI')
        row = answers.get(ev.digest('lp', system, it['id'], it['contexts']['candidate']))
        if row:
            rows.append((it, tok(row['answer'], add_special_tokens=False)['input_ids']))

    def grade(job):
        it, ids, cap = job
        text = tok.decode(ids[:cap], skip_special_tokens=True).strip()
        return cap, it['id'], it['domain'], bj.grade_routed(it['question'], it['reference'], text, it['domain'])['correct'], min(len(ids), cap)

    jobs = [(it, ids, cap) for cap in args.caps + [10_000] for it, ids in rows]
    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(grade, jobs))
    for cap in args.caps + [10_000]:
        rs = [r for r in res if r[0] == cap]
        sam = [r for r in rs if r[1].startswith('sample_')]
        acc = lambda d, xs: sum(r[3] for r in xs if r[2] == d) / max(1, sum(1 for r in xs if r[2] == d))
        cut = sum(1 for it, ids in rows if len(ids) > cap)
        print(f"cap {cap if cap < 10_000 else 'none':>5}: samples balanced {(acc('DONES', sam) + acc('AI', sam)) / 2:.3f}, "
              f"QASA {acc('AI', [r for r in rs if not r[1].startswith('sample_')]):.3f}, mean tokens {sum(r[4] for r in rs) / len(rs):.0f}, "
              f"answers cut {cut}/{len(rows)}")


if __name__ == '__main__':
    main()
