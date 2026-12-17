"""Prompt search scored on GENERATED answers, graded by the routed judge (all through the Ollama server).

Why: two searches scored by teacher-forced margins (prompt GA round 1, GCAD) picked winners that lost on generated
dev answers (97 and 100 vs 109), because a margin on fixed answers cannot see a prompt making the model write shorter
or refuse. Here every candidate writes its own answers and the judge grades them.

  search set  the 40 AI dev questions whose verdicts were most mixed across all earlier judged runs (the only ones a
              prompt change can realistically flip); score = judged correct on these.
  held set    the other AI dev questions; at the end the best few prompts and v156's answer all AI questions and
              must win on the held set too (by HOLD_BAR) before anything is called a winner.
  candidates  (a) reflective rewrite (GEPA-style): OLMo sees up to 3 questions the current best prompt got wrong
              (question, reference, its answer) and writes ONE general instruction sentence that would have fixed
              them, inserted into or replacing a sentence of the best prompt; (b) sentence-pool edits and crossover
              (prompt_ga's pool + round 2's context sentences).
  baseline    v156's prompt answered through the same Ollama path, so the comparison is like for like.

Ollama reloads its runner when num_ctx changes, so each generation writes candidates (8k), answers (12k), judges (8k).
Answers and verdicts are cached; a restart resumes. Needs start_olmo32b_fast.ps1 running.

    python answer_search.py --until 07:00          # search, then the held-set check
    python answer_search.py --smoke                # 2 questions, 1 written sentence
"""
import argparse
import json
import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # optimizer/prompt_ga.py exists too: lora's must win
import binary_judge as bj  # noqa: E402
import prompt_ga as g  # noqa: E402
from prompt_ga2 import clean  # noqa: E402

try:
    from prompt_ga2 import CONTEXT_POOL
except ImportError:
    CONTEXT_POOL = []

ev = bj.ev
L = g.L
OUT = L / 'asearch'
E = ROOT / 'results/evaluator_v2_20261014/ctx_v145'
ANSWER_OPTIONS = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024)
WRITE_OPTIONS = dict(temperature=0.9, top_p=0.95, num_ctx=8192, num_batch=1024, num_predict=80)
POOL = list(dict.fromkeys(g.POOL + CONTEXT_POOL))
N_SEARCH = 40
PROMOTE = 5  # search-set gain over v156 that triggers an immediate held-set check (racing)
HOLD_BAR = 2  # held-set gain over v156 needed (search-set gains are biased upward by selection)
WRITER_SYS = ('You improve the system prompt of a model that answers questions about research papers from retrieved '
              'excerpts. Reply with exactly one instruction sentence of at most 30 words and nothing else. The '
              'sentence must be general (no paper names, no topic words from the examples) and must tell the model '
              'what to do differently so that answers like the failed ones below would match the reference.')


def load():
    rows = {json.loads(l)['id']: json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')}
    items = {}
    for s in ('samples25', 'dones', 'scidqa60', 'spiqaB60'):
        for it in json.loads((E / f'contexts_{s}.json').read_text(encoding='utf-8')):
            items[it['id']] = dict(it, set=s)
    base_ids = [json.loads(l)['id'] for l in open(L / 'dev_answers_base.jsonl', encoding='utf-8')]
    ai = [k for k in base_ids if g.STOP_MARK in rows[k]['messages'][0]['content']
          and g.ANCHOR in rows[k]['messages'][0]['content']]
    votes = {k: [] for k in ai}
    for f in sorted(L.glob('**/*.routed.judged.json')):
        for k, v in json.loads(f.read_text(encoding='utf-8')).items():
            if k in votes:
                votes[k].append(bool(v['ok']))
    mixed = sorted(ai, key=lambda k: (abs(sum(votes[k]) / max(1, len(votes[k])) - 0.5), k))
    search = sorted(mixed[:N_SEARCH])
    held = sorted(k for k in ai if k not in search)
    base_text = rows[ai[0]]['messages'][0]['content'].split(g.ANCHOR, 1)[0].strip()
    return rows, items, search, held, g.sentences(base_text)


class Evaluator:
    def __init__(self, rows, items):
        self.rows, self.items = rows, items
        OUT.mkdir(parents=True, exist_ok=True)
        self.answers = ev.Store(OUT / 'answers.jsonl')
        bj.VERDICTS = ev.Store(OUT / 'verdicts.jsonl')

    def _answer(self, prompt, k):
        m = g.with_prompt(self.rows[k], prompt)
        key = ev.digest('asearch', m[0]['content'], m[1]['content'])
        row = self.answers.get(key)
        if row is None:
            opts = dict(ANSWER_OPTIONS, num_predict=int(self.rows[k].get('max_new_tokens', 800)))
            text = ev.generate(ev.chatml(m[0]['content'], m[1]['content']), opts).get('response', '').strip()
            row = dict(key=key, id=k, text=text)
            self.answers.put(row)
        return row['text']

    def run(self, prompts, ids):
        """{prompt: {id: (ok, answer)}}; all answers first, then all verdicts (one runner reload each way)."""
        jobs = [(p, k) for p in prompts for k in ids]
        with ThreadPoolExecutor(ev.PARALLEL) as pool:
            ans = dict(zip(jobs, pool.map(lambda j: self._answer(*j), jobs)))

        def grade(j):
            it = self.items[j[1]]
            v = bj.grade_routed(it['question'], it['reference'], ans[j], it.get('domain', 'AI'))
            return bool(v.get('correct'))
        with ThreadPoolExecutor(ev.PARALLEL) as pool:
            oks = dict(zip(jobs, pool.map(grade, jobs)))
        return {p: {k: (oks[(p, k)], ans[(p, k)]) for k in ids} for p in prompts}


def write_sentence(best, res, items, rng):
    fails = [k for k, (ok, _) in res.items() if not ok]
    rng.shuffle(fails)
    ex = []
    for k in fails[:3]:
        it = items[k]
        ex.append(f"Question: {it['question'][:400]}\nReference answer: {str(it['reference'])[:500]}\n"
                  f"Model answer (judged wrong): {res[k][1][:500]}")
    user = (f"Current system prompt:\n{g.join(best)}\n\nFailed examples:\n\n" + '\n\n'.join(ex)
            + '\n\nWrite the one new instruction sentence.')
    for attempt in range(3):
        opts = dict(WRITE_OPTIONS, seed=rng.randrange(10 ** 6))
        t = clean(ev.generate(ev.chatml(WRITER_SYS, user), opts).get('response', ''))
        if t and t not in best:
            return t
    return None


def place(best, sent, rng):
    s = list(best)
    if len(s) > 3 and rng.random() < 0.3:
        s[rng.randrange(1, len(s))] = sent
    else:
        s.insert(rng.randrange(1, len(s) + 1), sent)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='07:00')
    ap.add_argument('--children', type=int, default=4)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    rng = random.Random(11)
    rows, items, search, held, base = load()
    evl = Evaluator(rows, items)
    log = open(OUT / 'search.jsonl', 'a', encoding='utf-8')
    print(f'{len(search)} search / {len(held)} held AI questions; pool {len(POOL)} sentences', flush=True)
    if a.smoke:
        t0 = time.time()
        r = evl.run([g.join(base)], search[:2])
        print('smoke answers+verdicts', {k: v[0] for k, v in r[g.join(base)].items()}, f'{time.time() - t0:.0f}s', flush=True)
        print('smoke sentence:', write_sentence(base, r[g.join(base)], items, rng), flush=True)
        return
    now = datetime.now()
    stop = now.replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if stop <= now:
        stop = datetime.fromtimestamp(stop.timestamp() + 86400)
    print(f'search until {stop:%d %b %H:%M}', flush=True)

    scored = {}  # joined prompt -> (score, sentences, results)
    held_sc = {}  # joined prompt -> correct on the held set (only for promoted prompts and v156)
    ref = {}

    def held_check(ps):
        ps = [p for p in ps if p not in held_sc]
        if not ps:
            return
        hr = evl.run(ps, held)
        for p in ps:
            held_sc[p] = sum(ok for ok, _ in hr[p].values())
            log.write(json.dumps(dict(t=f'{datetime.now():%H:%M}', held=held_sc[p], n=len(held), prompt=p),
                                 ensure_ascii=False) + '\n')
            log.flush()
            print(f'  HELD-CHECK held {held_sc[p]}/{len(held)} (v156 {held_sc.get(ref.get("base"), "?")}) '
                  f'search {scored[p][0]}/{len(search)}', flush=True)

    def evaluate(cands):
        new = [c for c in cands if g.join(c) not in scored]
        if not new:
            return
        t0 = time.time()
        res = evl.run([g.join(c) for c in new], search)
        for c in new:
            p = g.join(c)
            sc = sum(ok for ok, _ in res[p].values())
            scored[p] = (sc, c, res[p])
            log.write(json.dumps(dict(t=f'{datetime.now():%H:%M}', score=sc, n=len(search), prompt=p), ensure_ascii=False) + '\n')
            log.flush()
            print(f'  score {sc}/{len(search)} ({(time.time() - t0) / len(new):.0f}s each) {p[:150]}', flush=True)
        if ref:  # racing: a big search-set win must hold on the unseen questions at once
            held_check([g.join(c) for c in new if scored[g.join(c)][0] >= ref['sc'] + PROMOTE])

    def alive(x):
        p = g.join(x[1])
        return p not in held_sc or p == ref['base'] or held_sc[p] - held_sc[ref['base']] >= HOLD_BAR

    evaluate([base])
    base_sc = scored[g.join(base)][0]
    ref.update(base=g.join(base), sc=base_sc)
    held_check([g.join(base)])
    gen = 0
    while datetime.now() < stop:
        gen += 1
        ranked = sorted([x for x in scored.values() if alive(x)], key=lambda x: -x[0])
        best_sc, best, best_res = ranked[0]
        print(f'gen {gen} {datetime.now():%H:%M} best {best_sc}/{len(search)} (v156 {base_sc}; '
              f'{len(scored) - len(ranked)} dropped after the held check): {g.join(best)}', flush=True)
        kids = []
        for i in range(a.children):
            parent_sc, parent, parent_res = ranked[min(len(ranked) - 1, rng.choice([0, 0, 1, 2]))]
            if i < a.children // 2:
                sent = write_sentence(parent, parent_res, items, rng)
                kid = place(parent, sent, rng) if sent else g.mutate(parent, rng)
                if sent:
                    print(f'  written: {sent}', flush=True)
            else:
                other = ranked[min(len(ranked) - 1, rng.randrange(4))][1]
                kid = g.cross(parent, other, rng) if rng.random() < 0.4 else list(parent)
                unused = [x for x in POOL if x not in kid]
                kid = g.mutate(kid, rng) if rng.random() < 0.5 or not unused else place(kid, rng.choice(unused), rng)
            if g.join(kid) not in scored and kid not in kids:
                kids.append(kid)
        evaluate(kids)

    # final: the best 3 surviving prompts not yet held-checked are checked too
    ranked = sorted([x for x in scored.values() if alive(x)], key=lambda x: -x[0])
    held_check([g.join(c) for _, c, _ in ranked if c != base][:3])
    bp = g.join(base)
    hres = evl.run([p for p in held_sc], held)  # all cached
    bh = held_sc[bp]
    out = dict(search_ids=search, held_ids=held, base=dict(prompt=bp, search=base_sc, held=bh), cands=[])
    print(f'HELD v156 search {base_sc}/{len(search)} held {bh}/{len(held)}', flush=True)
    for p in sorted((p for p in held_sc if p != bp), key=lambda p: -(held_sc[p] + scored[p][0])):
        h = held_sc[p]
        gains = sorted(k for k in held if hres[p][k][0] and not hres[bp][k][0])
        losses = sorted(k for k in held if not hres[p][k][0] and hres[bp][k][0])
        out['cands'].append(dict(prompt=p, sentences=scored[p][1], search=scored[p][0], held=h, held_gains=gains,
                                 held_losses=losses))
        print(f'HELD cand search {scored[p][0]}/{len(search)} held {h}/{len(held)} (+{len(gains)}/-{len(losses)}) {p}', flush=True)
    win = [c for c in out['cands'] if c['held'] - bh >= HOLD_BAR and c['search'] > base_sc]
    out['winner'] = max(win, key=lambda c: (c['held'] + c['search'])) if win else None
    json.dump(out, open(OUT / 'result.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('ASEARCH_DONE winner', bool(out['winner']), flush=True)


if __name__ == '__main__':
    main()
