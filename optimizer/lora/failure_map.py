"""Failure map of v156's dev answers: for every question, was the answer judged right, and did the context it was
written from hold the reference's key facts (hh_policy coverage: numbers + rarity-weighted terms)?

  wrong + coverage < 0.5  -> retrieval miss (the facts never reached the model)
  wrong + coverage >= 0.5 -> answer-side (the facts were there; the answer missed them)
  ungradeable (judge stress test) are kept apart.
    python optimizer/lora/failure_map.py   -> results/lora/failmap/failmap.json
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
sys.path.insert(0, str(ROOT / 'optimizer/lora'))
import hh_policy  # noqa: E402
import judge_v2_rank  # noqa: E402

L = ROOT / 'results/lora'
_W = re.compile(r'[a-z][a-z0-9\-]{2,}')


def context(msgs):
    m = msgs if isinstance(msgs, list) else eval(msgs)
    return '\n'.join(x['content'] for x in m if x['role'] == 'user')


def main():
    prompts = {r['id']: r for r in map(json.loads, open(L / 'dev_prompts.jsonl', encoding='utf-8'))}
    judged = json.loads((L / 'dev_answers_base.routed.judged.json').read_text(encoding='utf-8'))
    drop, _ = judge_v2_rank.ungradeable()
    ctx = {k: context(p['messages']) for k, p in prompts.items()}
    df = Counter()
    for c in ctx.values():
        df.update(set(_W.findall(c.lower())))
    rows = []
    for k, p in prompts.items():
        it = dict(id=k, question=p['question'], reference=p['reference'], domain='DONES' if p['set'] == 'dones' or (
            p['set'] == 'samples25' and int(k.split('_')[1]) <= 10) else 'AI')
        nums, terms = hh_policy.targets(it, df, len(ctx))
        cov = hh_policy.coverage([ctx[k]], nums, terms)
        ok = judged[k]['ok']
        cls = 'right' if ok else ('ungradeable' if k in drop else ('retrieval' if cov < 0.5 else 'answer'))
        rows.append(dict(id=k, set=p['set'], domain=it['domain'], ok=ok, coverage=round(cov, 2), cls=cls,
                         words=len(judged[k]['answer'].split()), question=p['question'], reference=p['reference'],
                         answer=judged[k]['answer']))
    (L / 'failmap/failmap.json').write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding='utf-8')
    print(Counter((r['set'], r['cls']) for r in rows))
    print('right answers with coverage < 0.5:', sum(r['ok'] and r['coverage'] < 0.5 for r in rows))


if __name__ == '__main__':
    main()
