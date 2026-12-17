"""A/B: v88 answer request vs the same request plus answer_intent.guidance() (target document + one intent line),
on the 25 public samples, 40 QASA, SPIQA test-B 60 and SciDQA 60, same contexts, routed judge. Writes every changed
pair to results/intent_probe/changed.md for reading.

    python optimizer/intent_probe.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj
from answer_intent import guidance, intent

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/intent_probe'
PKG = ROOT / 'dist/submission_v88_fast_w100_candidate'
SETS = {'samples25': E / 'v87b/contexts_samples25.json', 'qasa40': E / 'qasa40_compact_prune30.json',
        'spiqaB60': E / 'v88/contexts_spiqaB60.json', 'scidqa60': E / 'v88/contexts_scidqa60.json'}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    system = (PKG / 'system_prompt.txt').read_text(encoding='utf-8-sig').strip()
    opts = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=160)
    jobs = []
    for name, path in SETS.items():
        for it in json.loads(path.read_text(encoding='utf-8')):
            it.setdefault('domain', 'AI')
            jobs.append((name, it))

    def answer(it, extra):
        ctx = it['contexts']['candidate']
        user = ev.user_message(it['question'], ctx) + (f'\n\n{extra}' if extra else '')
        key = ev.digest('intent', system, user)
        row = ev.ANSWERS.get(key)
        if row is None:
            r = ev.generate(ev.chatml(system, user), opts)
            row = dict(key=key, id=it['id'], answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
            ev.ANSWERS.put(row)
        return row

    def run(job):
        name, it = job
        g = guidance(it['question'], it['contexts']['candidate'])
        a = answer(it, '')
        b = answer(it, g) if g else a
        va = bj.grade_routed(it['question'], it['reference'], a['answer'], it['domain'])['correct']
        vb = bj.grade_routed(it['question'], it['reference'], b['answer'], it['domain'])['correct'] if g else va
        return name, it, g, a, b, bool(va), bool(vb)

    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(run, jobs))
    md = ['# Intent guidance: changed answers', '']
    for name in SETS:
        rs = [r for r in res if r[0] == name]
        base, new = sum(r[5] for r in rs), sum(r[6] for r in rs)
        up = sum(1 for r in rs if r[6] and not r[5])
        down = sum(1 for r in rs if r[5] and not r[6])
        guided = sum(1 for r in rs if r[2])
        tok = lambda k: round(sum(r[k]['tokens'] for r in rs) / len(rs))
        line = f'{name}: base {base}/{len(rs)} -> guided {new}/{len(rs)} ({up} up, {down} down; {guided} guided; tokens {tok(3)} -> {tok(4)})'
        print(line, flush=True)
        md += [f'## {line}', '']
        for r in rs:
            if r[2] and r[3]['answer'] != r[4]['answer']:
                md += [f"### {r[1]['id']} [{intent(r[1]['question'])}] base {'ok' if r[5] else 'WRONG'} -> guided {'ok' if r[6] else 'WRONG'}",
                       f"Q: {' '.join(r[1]['question'].split())[:400]}", f"REF: {' '.join(r[1]['reference'].split())[:500]}",
                       f"GUIDANCE: {r[2]}", f"BASE: {' '.join(r[3]['answer'].split())}", f"GUIDED: {' '.join(r[4]['answer'].split())}", '']
    (OUT / 'changed.md').write_text('\n'.join(md), encoding='utf-8')
    print('done')


if __name__ == '__main__':
    main()
