"""Confirm the OLMo-rerank A/B flips with the 3-seed judge v2 vote (needs the experiment server).

    python optimizer/lora/olmorr_vote.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
O = ROOT / 'results/lora/olmorr'
sys.path.insert(0, str(ROOT / 'optimizer'))
import binary_judge as bj  # noqa: E402


def main():
    bj.VERDICTS = bj.ev.Store(ROOT / 'results/lora/verdicts.jsonl')
    a = json.loads((O / 'ab_base.routed.judged.json').read_text(encoding='utf-8'))
    b = json.loads((O / 'ab_new.routed.judged.json').read_text(encoding='utf-8'))
    items = {}
    E = ROOT / 'results/evaluator_v2_20261014'
    for s in ('samples25', 'dones', 'scidqa60', 'spiqaB60'):
        for it in json.loads((E / 'ctx_v145' / f'contexts_{s}.json').read_text(encoding='utf-8')):
            items[it['id']] = it
    flips = [k for k in b if k in a and a[k]['ok'] != b[k]['ok']]
    res = []
    for k in flips:
        it = items[k]
        d = it.get('domain', 'AI')
        va = bool(bj.grade_v2_vote(it['question'], it['reference'], a[k]['answer'], d)['correct'])
        vb = bool(bj.grade_v2_vote(it['question'], it['reference'], b[k]['answer'], d)['correct'])
        res.append(dict(id=k, set=a[k]['set'], routed_base=a[k]['ok'], routed_new=b[k]['ok'], vote_base=va, vote_new=vb))
        print(res[-1], flush=True)
    (O / 'vote.json').write_text(json.dumps(res, indent=1), encoding='utf-8')
    g = [r['id'] for r in res if r['vote_new'] and not r['vote_base']]
    l = [r['id'] for r in res if r['vote_base'] and not r['vote_new']]
    print(f'VOTE_DONE flips {len(res)}: confirmed gains {len(g)} {g}; confirmed losses {len(l)} {l}')


if __name__ == '__main__':
    main()
