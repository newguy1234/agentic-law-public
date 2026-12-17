"""A/B on the questions answer_intent.length_budget() gives the long budget: guided answers at the fixed 100 words /
160 tokens (from intent_probe) vs guided answers at 180 words / 300 tokens. Routed judge + changed pairs for reading.

    python optimizer/length_adapt_probe.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj
import intent_probe as ip
from answer_intent import guidance, length_budget

OUT = ip.ROOT / 'results/length_adapt'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(ip.OUT / 'answers.jsonl')   # shares the intent-probe cache (fixed-budget arm)
    bj.VERDICTS = ev.Store(ip.OUT / 'verdicts.jsonl')
    system = (ip.PKG / 'system_prompt.txt').read_text(encoding='utf-8-sig').strip()
    jobs = []
    for name, path in ip.SETS.items():
        for it in json.loads(path.read_text(encoding='utf-8')):
            it.setdefault('domain', 'AI')
            if length_budget(it['question'])[0] > 100:
                jobs.append((name, it))

    def answer(it, sys_text, cap):
        g = guidance(it['question'], it['contexts']['candidate'])
        user = ev.user_message(it['question'], it['contexts']['candidate']) + (f'\n\n{g}' if g else '')
        key = ev.digest('intent', sys_text, user) if cap == 160 else ev.digest('adapt', sys_text, user, str(cap))
        row = ev.ANSWERS.get(key)
        if row is None:
            r = ev.generate(ev.chatml(sys_text, user), dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=cap))
            row = dict(key=key, id=it['id'], answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
            ev.ANSWERS.put(row)
        return row

    def run(job):
        name, it = job
        words, cap = length_budget(it['question'])
        a = answer(it, system, 160)
        b = answer(it, system.replace('under 100 words', f'under {words} words'), cap)
        va = bj.grade_routed(it['question'], it['reference'], a['answer'], it['domain'])['correct']
        vb = bj.grade_routed(it['question'], it['reference'], b['answer'], it['domain'])['correct']
        return name, it, a, b, bool(va), bool(vb)

    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(run, jobs))
    up = sum(r[5] and not r[4] for r in res)
    down = sum(r[4] and not r[5] for r in res)
    print(f'{len(res)} long-budget questions: fixed {sum(r[4] for r in res)} -> adaptive {sum(r[5] for r in res)} '
          f'({up} up, {down} down); tokens {sum(r[2]["tokens"] for r in res) / len(res):.0f} -> {sum(r[3]["tokens"] for r in res) / len(res):.0f}')
    md = []
    for name, it, a, b, va, vb in res:
        md += [f"### {it['id']} fixed {'ok' if va else 'WRONG'} -> adaptive {'ok' if vb else 'WRONG'}",
               f"Q: {' '.join(it['question'].split())[:300]}", f"REF: {' '.join(it['reference'].split())[:600]}",
               f"FIXED ({a['tokens']} tok): {' '.join(a['answer'].split())}", f"ADAPTIVE ({b['tokens']} tok): {' '.join(b['answer'].split())}", '']
    (OUT / 'pairs.md').write_text('\n'.join(md), encoding='utf-8')


if __name__ == '__main__':
    main()
