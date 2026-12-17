"""Answer a dev set with several packages, each with its own system prompt and MAX_NEW_TOKENS, on contexts built by
optimizer/dev_contexts.py, and grade with the domain-routed judge. Prints accuracy by evidence type and tokens.

    python optimizer/bench_eval.py --set spiqaB60 --packages v84=dist/submission_v84_all_positive_candidate ...
"""
import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--packages', nargs='+', required=True, help='name=package_dir; contexts in E/<name>/contexts_<set>.json')
    args = ap.parse_args()
    out = ROOT / 'results/bench_eval' / args.set
    out.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    bj.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    meta = {i['id']: i for i in json.loads((E / f'dev_{args.set}.json').read_text(encoding='utf-8'))}
    jobs = []
    for spec in args.packages:
        name, pkg = spec.split('=', 1)
        pkg = ROOT / pkg
        system = (pkg / 'system_prompt.txt').read_text(encoding='utf-8-sig').strip()
        cap = int(re.search(r'^MAX_NEW_TOKENS = (\d+)', (pkg / 'main.py').read_text(encoding='utf-8-sig'), re.M).group(1))
        items = json.loads((E / name / f'contexts_{args.set}.json').read_text(encoding='utf-8'))
        jobs += [(name, system, cap, it) for it in items]

    def run(job):
        name, system, cap, it = job
        ctx = it['contexts']['candidate']
        opts = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=cap)
        key = ev.digest('bench', system, it['id'], ctx, str(cap))
        row = ev.ANSWERS.get(key)
        if row is None:
            r = ev.generate(ev.chatml(system, ev.user_message(it['question'], ctx)), opts)
            row = dict(key=key, id=it['id'], answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
            ev.ANSWERS.put(row)
        v = bj.grade_routed(it['question'], it['reference'], row['answer'], meta[it['id']].get('domain', 'AI'))
        return name, it['id'], bool(v['correct']), row['tokens']

    with ThreadPoolExecutor(2) as pool:
        res = list(pool.map(run, jobs))
    summary = {}
    for spec in args.packages:
        name = spec.split('=', 1)[0]
        rs = [r for r in res if r[0] == name]
        by = {}
        for r in rs:
            by.setdefault(meta[r[1]].get('evidence', 'all'), []).append(r[2])
        summary[name] = dict(accuracy=round(sum(r[2] for r in rs) / len(rs), 3),
                             by_evidence={k: f'{sum(v)}/{len(v)}' for k, v in by.items()},
                             mean_tokens=round(sum(r[3] for r in rs) / len(rs)), per_question={r[1]: int(r[2]) for r in rs})
        print(name, {k: v for k, v in summary[name].items() if k != 'per_question'}, flush=True)
    (out / 'results.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
