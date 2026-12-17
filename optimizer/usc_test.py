"""Universal self-consistency (Chen et al. 2023) on AI questions with the short-answer prompt: one greedy draft +
K sampled drafts, then one selection call picks the most consistent draft. Short answers (~200 tokens) make the
extra drafts cheap. Compares greedy vs selected (and the oracle: any draft correct) with the local binary judge,
and writes every changed pair for strict grading.

    python optimizer/usc_test.py [--k 3]
"""
import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/usc'

SELECT = """Several answers to the same question follow. Select the answer that is most consistent with the
majority of the answers (the claim most of them agree on), preferring the one that states that shared claim most
precisely.

Question: {question}

{answers}

Reply with one line: BEST: <number>"""
SELECT_CTX = """Several answers to the same question follow, then the context they were written from. Select the
answer whose central claim is best supported by the context and agrees with the majority of the answers.

Question: {question}

{answers}

Context:
{context}

Reply with one line: BEST: <number>"""


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(OUT / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--k', type=int, default=3)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ev.ANSWERS = ev.Store(OUT / 'answers.jsonl')
    bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')
    sel_store = ev.Store(OUT / 'selections.jsonl')
    system = (ROOT / 'prompts/ga_best_9c3c.txt').read_text(encoding='utf-8').strip()
    items = [i for i in json.loads((E / 'prompt_ga_contexts_d1_p30.json').read_text(encoding='utf-8')) if i['domain'] == 'AI']
    items += json.loads((E / 'qasa40_compact_prune30.json').read_text(encoding='utf-8'))
    log(f'{len(items)} AI questions, k={args.k}')
    greedy_opts = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=800)

    def draft(item, opts):
        context = item['contexts']['candidate']
        key = ev.digest('answer', system, item['id'], context, json.dumps(opts, sort_keys=True))
        row = ev.ANSWERS.get(key)
        if row is None:
            r = ev.generate(ev.chatml(system, ev.user_message(item['question'], context)), opts)
            row = dict(key=key, id=item['id'], answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
            ev.ANSWERS.put(row)
        return row['answer']

    def drafts(item):
        return [draft(item, greedy_opts if s == 0 else dict(greedy_opts, temperature=0.7, seed=1000 + s))
                for s in range(args.k + 1)]

    def select(item, ds, with_ctx):
        listing = '\n\n'.join(f'Answer {n + 1}:\n{d}' for n, d in enumerate(ds))
        prompt = (SELECT_CTX if with_ctx else SELECT).format(question=item['question'], answers=listing,
                                                             context=item['contexts']['candidate'])
        key = ev.digest('usc', prompt)
        row = sel_store.get(key)
        if row is None:
            text = ev.generate(ev.chatml('You compare answers.', prompt),
                               dict(temperature=0, seed=5, num_ctx=12288, num_batch=1024, num_predict=20)).get('response', '')
            m = re.search(r'BEST:\s*(\d+)', text)
            n = int(m.group(1)) - 1 if m else 0
            row = dict(key=key, pick=n if 0 <= n < len(ds) else 0, raw=text[:80])
            sel_store.put(row)
        return row['pick']

    def one(item):
        ds = drafts(item)
        a, b = select(item, ds, False), select(item, ds, True)
        ok = [bj.grade(item['question'], item['reference'], d)['correct'] for d in ds]
        return item['id'], dict(drafts=ds, ok=ok, pick=a, pick_ctx=b)

    res = {}
    with ThreadPoolExecutor(2) as pool:  # the experiment server has 2 parallel slots
        for qid, r in pool.map(one, items):
            res[qid] = r
            if len(res) % 10 == 0:
                log(f'{len(res)}/{len(items)}')
    n = len(res)
    acc = lambda f: sum(f(r) for r in res.values()) / n
    summary = dict(n=n, greedy=acc(lambda r: r['ok'][0]), usc=acc(lambda r: r['ok'][r['pick']]),
                   usc_ctx=acc(lambda r: r['ok'][r['pick_ctx']]), oracle=acc(lambda r: any(r['ok'])),
                   majority=acc(lambda r: sum(r['ok']) * 2 > len(r['ok'])),
                   picked_greedy=acc(lambda r: r['pick'] == 0), picked_greedy_ctx=acc(lambda r: r['pick_ctx'] == 0))
    (OUT / 'results.json').write_text(json.dumps(dict(summary=summary, rows=res), indent=1, ensure_ascii=False), encoding='utf-8')
    log('summary ' + json.dumps({k: round(v, 3) if isinstance(v, float) else v for k, v in summary.items()}))
    log('done')


if __name__ == '__main__':
    main()
