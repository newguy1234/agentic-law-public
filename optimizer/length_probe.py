"""How short can answers get before accuracy drops? The GA's best prompt with tighter word limits, on the 25 public
samples (v85 contexts) + 40 QASA AI questions, graded by the domain-routed judge (binary_judge.grade_routed).

    python optimizer/length_probe.py
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/length_probe'
BASE = (ROOT / 'prompts/ga_best_9c3c.txt').read_text(encoding='utf-8').strip()
VARIANTS = {f'w{n}': BASE.replace('Keep the answer under 150 words.', f'Keep the answer under {n} words.') for n in (150, 100, 80, 50)}
OPTS = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=800)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    items = json.loads((E / 'v85/contexts_samples25.json').read_text(encoding='utf-8'))
    items += json.loads((E / 'qasa40_compact_prune30.json').read_text(encoding='utf-8'))
    for it in items:
        it.setdefault('domain', 'AI')

    def run(job):
        name, it = job
        system = VARIANTS[name]
        ctx = it['contexts']['candidate']
        key = ev.digest('lp', system, it['id'], ctx)
        row = ev.ANSWERS.get(key)
        if row is None:
            r = ev.generate(ev.chatml(system, ev.user_message(it['question'], ctx)), OPTS)
            row = dict(key=key, id=it['id'], answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
            ev.ANSWERS.put(row)
        v = bj.grade_routed(it['question'], it['reference'], row['answer'], it['domain'])
        return name, it['id'], it['domain'], bool(v['correct']), row['tokens']

    jobs = [(n, it) for n in VARIANTS for it in items]
    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(run, jobs))
    summary = {}
    for n in VARIANTS:
        rows = [r for r in res if r[0] == n]
        sam = [r for r in rows if r[1].startswith('sample_')]
        dom = lambda d, rs: sum(r[3] for r in rs if r[2] == d) / max(1, sum(1 for r in rs if r[2] == d))
        summary[n] = dict(samples_balanced=round((dom('DONES', sam) + dom('AI', sam)) / 2, 3),
                          samples_dones=round(dom('DONES', sam), 3), samples_ai=round(dom('AI', sam), 3),
                          qasa_ai=round(dom('AI', [r for r in rows if not r[1].startswith('sample_')]), 3),
                          mean_tokens=round(sum(r[4] for r in rows) / len(rows)),
                          per_question={r[1]: [int(r[3]), r[4]] for r in rows})
        print(n, {k: v for k, v in summary[n].items() if k != 'per_question'}, flush=True)
    (OUT / 'results.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    print('done')


if __name__ == '__main__':
    main()
