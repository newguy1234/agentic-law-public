"""Round 2 of the activation-scored prompt search: the sentence pool is no longer fixed.

Round 1 (prompt_ga.py) could only rearrange 24 hand-written sentences. Round 2 keeps its scoring (same 36 pairs, same
20/16 split, margin + RAGTruth projection, scores reused from round 1's cache) and adds three sources of sentences:

1. Context-description sentences: the answer path has no tools, so these describe what the model is given (passages
   tagged [D12] + paper title, possibly from several papers, cut mid-sentence; figure notes tagged [Figure N, page N];
   the question placed before the context).
2. Direction words (logit lens): the RAGTruth faithfulness direction (and the GCAD delta, if gcad.py has run) is read
   through the model's final norm and output layer on CPU. The side faithful steering pushes away from reads as vague,
   generic wording (typically, often, sometimes, depending, broader, might, ...); those words are given to the writer.
3. LLM-written mutations (OPRO-style): half of the mutations ask OLMo itself, given the best prompts with their scores
   and the direction words, to write one new instruction sentence or rewrite one existing sentence. Every written
   sentence is still scored by activations like any other; nothing is accepted on the writer's say-so.

Pairs: the same 36 dev pairs (20 train / 16 held out) plus 80 of the 107 STaR pairs on training questions (wrong
self-answer vs its judged-correct rewrite), 40 added to train and a disjoint 40 to held-out; scores are reported per
part. Seeds: v156's prompt and round 1's best training prompts (re-scored on the larger set). Held-out check: base, round 1's best, and round 2's best
four. If round 2's best beats both on held-out pairs it answers every AI dev question (as the package does).

    python prompt_ga2.py --until 19:30 [--pop 8] [--llm 0.5]
    python prompt_ga2.py --smoke      # score base on 2 pairs and print 3 written sentences
"""
import argparse
import json
import random
import re
import time
from datetime import datetime

import torch

from prompt_ga import ANCHOR, L, POOL, STOP_MARK, Scorer, cross, join, load_pairs, rank, sentences, with_prompt

OUT = L / 'prompt_ga2'
R1 = L / 'prompt_ga'
CONTEXT_POOL = [
    'The context is a set of retrieved passages; each starts with a tag such as [D12] and the title of its paper.',
    'Passages from several papers may be mixed: answer from the paper the question names and ignore the others.',
    'Passages are excerpts and may be cut mid-sentence; combine passages from the same paper when the answer spans them.',
    'Lines tagged [Figure N, page N] describe a figure of that paper; use them when the question is about a figure.',
    'The question comes before the context: read all passages of the named paper before answering.',
]
FALLBACK_AVOID = ['typically', 'often', 'sometimes', 'depending', 'broader', 'general', 'might', 'potential',
                  'implicit', 'outside', 'related']
WRITER_SYS = ('You improve system prompts. Reply with exactly one sentence of at most 25 words and nothing else: '
              'no quotes, no list marker, no explanation.')


def lens_words(vec, k=15):
    """Words the output layer reads off a residual-stream direction (final norm weight, lm_head; CPU, bf16 shards)."""
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    from transformers import AutoTokenizer
    from gen_dev import MODEL
    idx = json.load(open(hf_hub_download(MODEL, 'model.safetensors.index.json')))['weight_map']

    def get(name):
        with safe_open(hf_hub_download(MODEL, idx[name]), 'pt') as f:
            return f.get_tensor(name).float()
    W, g = get('lm_head.weight'), get('model.norm.weight')
    tok = AutoTokenizer.from_pretrained(MODEL)

    def top(x):
        s = W @ (g * x / x.norm())
        s = s - s.mean()
        out = []
        for i in s.topk(500).indices.tolist():
            t = tok.decode([i]).strip()
            if t.isalpha() and t.islower() and len(t) > 3 and t not in out:
                out.append(t)
            if len(out) >= k:
                break
        return out
    return top(vec), top(-vec)


def direction_words():
    """Away-from words of the RAGTruth direction (+ both sides of the GCAD delta if present); cached in OUT."""
    f = OUT / 'direction_words.json'
    if f.exists():
        return json.load(open(f, encoding='utf-8'))
    res = {}
    try:
        v = torch.load(L / 'steer_rt.pt')['vectors'].float().mean(0)
        res['ragtruth_toward'], res['ragtruth_away'] = lens_words(v)
        gp = L / 'gcad/gcad_vectors.pt'
        if gp.exists():
            gv = torch.stack([x.float() for x in torch.load(gp)['delta']]).mean(0)
            res['gcad_toward'], res['gcad_away'] = lens_words(gv)
    except Exception as e:
        print('direction words failed, using the fallback list:', repr(e), flush=True)
    res.setdefault('ragtruth_away', FALLBACK_AVOID)
    json.dump(res, open(f, 'w', encoding='utf-8'), indent=1)
    return res


def clean(text):
    """One usable instruction sentence from the writer's reply, or None."""
    t = text.strip().split('\n')[0].strip().strip('"\'`*-• ').strip()
    t = re.sub(r'^(new sentence|sentence|rewritten|answer)\s*:\s*', '', t, flags=re.I).strip().strip('"\'')
    if not t or t[-1] not in '.!':
        return None
    n = len(t.split())
    if n < 4 or n > 35 or ANCHOR in t or 'words' in t.lower() or any(c in t for c in '{}<>|#=_\\%$@^~'):
        return None
    if not t[0].isupper() or not t.isascii():
        return None
    word = re.compile(r"[A-Za-z][a-z]*(?:[-'][A-Za-z][a-z]*)*|[A-Z]+[0-9]*|[0-9]+(?:\.[0-9]+)?|e\.g|i\.e")
    plain = [w for w in t.split() if word.fullmatch(w.strip('"\'()[],.;:!?'))]
    if len(plain) < 0.85 * n:  # mostly ordinary words: no camelCase, code or token salad
        return None
    return t


class Writer:
    """OLMo writes or rewrites one sentence, shown the best prompts with scores and the direction words."""

    def __init__(self, model, tok, words, seed=0):
        self.model, self.tok = model, tok
        self.avoid = words.get('ragtruth_away', FALLBACK_AVOID)[:12]
        self.gen = torch.Generator().manual_seed(seed)  # CPU: only draws the per-call sampling seed
        self.log = OUT / 'written.jsonl'

    @torch.no_grad()
    def ask(self, user):
        msgs = [{'role': 'system', 'content': WRITER_SYS}, {'role': 'user', 'content': user}]
        ids = self.tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors='pt', return_dict=True)
        ids = ids.to(self.model.device)
        torch.manual_seed(int(torch.randint(0, 2**31 - 1, (1,), generator=self.gen)))
        out = self.model.generate(**ids, max_new_tokens=60, do_sample=True, temperature=0.9, top_p=0.95,
                                  pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(out[0][ids['input_ids'].shape[-1]:], skip_special_tokens=True)

    def mutate(self, s, ranked, rng):
        """ranked: [(margin, prompt sentences)] best first. Returns new sentences or None."""
        shown = '\n'.join(f'[score {m:+.4f}] {join(p)}' for m, p in ranked[:4])
        intro = ('A model answers questions about research papers from retrieved passages. These are system prompts '
                 'for it with scores; a higher score means the model prefers the correct answer over a wrong one more '
                 f'strongly.\n\n{shown}\n\nWrong answers tend to drift into vague, generic wording such as: '
                 f'{", ".join(self.avoid)}.\n\n')
        rewrite = rng.random() < 0.4 and len(s) > 1
        if rewrite:
            i = rng.randrange(len(s))
            task = (f'Rewrite this sentence of the best prompt so that it works better, keeping its purpose:\n{s[i]}\n'
                    'Output only the rewritten sentence.')
        else:
            task = ('Write one new instruction sentence that is not in the best prompt and would make the answers '
                    'more correct and more specific to the paper. Output only the sentence.')
        raw = self.ask(intro + task)
        t = clean(raw)
        with open(self.log, 'a', encoding='utf-8') as f:
            f.write(json.dumps(dict(op='rewrite' if rewrite else 'new', raw=raw, kept=t), ensure_ascii=False) + '\n')
        if not t or t in s:
            return None
        s = list(s)
        if rewrite:
            s[i] = t
        elif len(s) < 11:
            s.insert(rng.randrange(1, len(s) + 1), t)
        else:
            s[rng.randrange(1, len(s))] = t
        return s


def pool_mutate(s, rng, pool):
    s = list(s)
    op = rng.choice(['insert', 'insert', 'replace', 'delete', 'swap'])
    unused = [x for x in pool if x not in s]
    if op == 'insert' and unused and len(s) < 11:
        s.insert(rng.randrange(1, len(s) + 1), rng.choice(unused))
    elif op == 'replace' and unused and len(s) > 1:
        s[rng.randrange(len(s))] = rng.choice(unused)
    elif op == 'delete' and len(s) > 3:
        s.pop(rng.randrange(1, len(s)))
    elif op == 'swap' and len(s) > 2:
        i = rng.randrange(1, len(s) - 1)
        s[i], s[i + 1] = s[i + 1], s[i]
    return s


def load_star():
    """STaR contrast pairs on training questions: the model's own wrong answer and its judged-correct rewrite of the
    same question (star_targets.py: written with the reference as a hint, kept only if correct and hint-free)."""
    base = {json.loads(l)['id']: json.loads(l) for l in open(L / 'self/dev_answers_base.jsonl', encoding='utf-8')}
    out = []
    for l in open(L / 'train_star.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if not r.get('star') or r['id'] not in base or not base[r['id']]['answer'].strip():
            continue
        sys_ = r['messages'][0]['content']
        if STOP_MARK in sys_ and ANCHOR in sys_:
            out.append(dict(id=r['id'], row=dict(messages=r['messages']), good=r['answer'],
                            bad=base[r['id']]['answer'], star=True))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='19:30')
    ap.add_argument('--pop', type=int, default=8)
    ap.add_argument('--train', type=int, default=20)
    ap.add_argument('--star', type=int, default=40, help='STaR pairs added to train and, disjoint, to held-out')
    ap.add_argument('--llm', type=float, default=0.5, help='share of mutations written by the model')
    ap.add_argument('--steer', default=str(L / 'steer_rt.pt'))
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--no-gen', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stop = now.replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if stop <= now:
        stop = datetime.fromtimestamp(stop.timestamp() + 86400)
    pairs, rows = load_pairs()
    assert len(pairs) == 36, f'{len(pairs)} pairs, round 1 had 36: the judged answer files changed'
    rng = random.Random(0)
    rng.shuffle(pairs)  # same split as round 1
    train, held = pairs[:a.train], pairs[a.train:]
    base = sentences(rows[train[0]['id']]['messages'][0]['content'].split(ANCHOR, 1)[0])
    star = load_star()
    random.Random(1).shuffle(star)
    assert len(star) >= 2 * a.star, f'only {len(star)} STaR pairs'
    train, held = train + star[:a.star], held + star[a.star:2 * a.star]
    words = direction_words()
    print(f'{len(pairs)} dev pairs + {len(star)} STaR pairs: {len(train)} train, {len(held)} held out (dev '
          f'{a.train}/{len(pairs) - a.train}, STaR {a.star}/{a.star}); search until {stop:%d %b %H:%M}', flush=True)
    print('direction words:', json.dumps(words, ensure_ascii=False), flush=True)

    # round 1 keys 'train'/'held' (dev pairs only) are used for seeding; round 2 scores use 'train2'/'held2'
    seen, parts = {}, {}
    for f in (R1 / 'scores.jsonl', OUT / 'scores.jsonl'):
        if f.exists():
            for l in open(f, encoding='utf-8'):
                r = json.loads(l)
                seen[(r['split'], r['prompt'])] = (r['margin'], r['proj'])
                if 'margin_dev' in r:
                    parts[(r['split'], r['prompt'])] = (r['margin_dev'], r['margin_star'])
    r1_train = sorted(((v[0], k[1]) for k, v in seen.items() if k[0] == 'train'), reverse=True)
    r1_best = sentences(r1_train[0][1].split(ANCHOR)[0].strip()) if r1_train else base
    if (R1 / 'result.json').exists():  # round 1's held-out winner, if it finished
        r1_best = json.load(open(R1 / 'result.json', encoding='utf-8'))['best']['s']

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from gen_dev import MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    sc = Scorer(model, tok, a.steer)
    wr = Writer(model, tok, words)
    if a.smoke:
        t0 = time.time()
        print('smoke dev+STaR', sc.score(join(base), [train[0], train[-1]]), f'{(time.time() - t0) / 2:.1f}s per pair',
              flush=True)
        for _ in range(3):
            t0 = time.time()
            print('written:', wr.mutate(base, [(0.0, base)], rng), f'{time.time() - t0:.0f}s', flush=True)
        return

    pool = list(dict.fromkeys(POOL + CONTEXT_POOL))
    cache_f = OUT / 'scores.jsonl'

    def fit(s, split='train'):
        p, key = join(s), split + '2'
        if (key, p) not in seen:
            t0 = time.time()
            ps = train if split == 'train' else held
            dev = [x for x in ps if not x.get('star')]
            st = [x for x in ps if x.get('star')]
            md, pd = sc.score(p, dev)
            ms, pst = sc.score(p, st) if st else (md, pd)
            m = (md * len(dev) + ms * len(st)) / len(ps)  # mean over all pairs
            pr = (pd * len(dev) + pst * len(st)) / len(ps)
            seen[(key, p)], parts[(key, p)] = (m, pr), (md, ms)
            with open(cache_f, 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(split=key, prompt=p, margin=m, proj=pr, margin_dev=md, margin_star=ms,
                                        seconds=round(time.time() - t0)), ensure_ascii=False) + '\n')
            print(f'  [{split}] margin {m:+.4f} (dev {md:+.4f}, STaR {ms:+.4f}) proj {pr:+.3f} '
                  f'({time.time() - t0:.0f}s) n={len(s)}', flush=True)
        m, pr = seen[(key, p)]
        md, ms = parts.get((key, p), (None, None))
        return dict(s=s, margin=m, proj=pr, margin_dev=md, margin_star=ms)

    def child(parent, popu):
        if rng.random() < a.llm:
            ranked = [(x['margin'], x['s']) for x in sorted(popu, key=lambda x: -x['margin'])]
            try:
                s = wr.mutate(parent, ranked, rng)
                if s:
                    for x in s:  # a written sentence that scores joins the pool for later pool mutations
                        if x not in pool and x not in base:
                            pool.append(x)
                    return s
            except Exception as e:
                print('writer failed:', repr(e), flush=True)
        return pool_mutate(parent, rng, pool)

    seeds = [base, r1_best] + [sentences(p.split(ANCHOR)[0].strip()) for _, p in r1_train[:a.pop]]
    seeds = [s for i, s in enumerate(seeds) if join(s) not in {join(x) for x in seeds[:i]}][:a.pop]
    popu = [fit(s) for s in seeds]
    while len(popu) < a.pop:
        popu.append(fit(child(base, popu)))
    gen = 0
    while datetime.now() < stop:
        gen += 1
        r1, r2 = rank(popu, 'margin'), rank(popu, 'proj')
        order = sorted(range(len(popu)), key=lambda i: 2 * r1[i] + r2[i])
        popu = [popu[i] for i in order]
        b = popu[0]
        print(f'gen {gen} {datetime.now():%H:%M} best margin {b["margin"]:+.4f} proj {b["proj"]:+.3f}: {join(b["s"])}',
              flush=True)
        elite = popu[:2]
        kids = []
        while len(kids) < a.pop - 2 and datetime.now() < stop:
            p1, p2 = rng.sample(popu[:max(4, a.pop // 2)], 2)
            c = cross(p1['s'], p2['s'], rng) if rng.random() < 0.4 else list(p1['s'])
            kids.append(fit(child(c, popu)))
        popu = elite + kids

    # held-out: base, round 1's best, and the best four other round-2 training prompts (dev + STaR held-out pairs)
    new = sorted(((v[0], k[1]) for k, v in seen.items() if k[0] == 'train2'), reverse=True)
    new = [x for x in new if x[1] not in (join(base), join(r1_best))]
    cands = [base, r1_best] + [sentences(p.split(ANCHOR)[0].strip()) for _, p in new[:4]]
    held_res = [fit(c, 'held') for c in cands]
    best = max(held_res[2:], key=lambda r: r['margin']) if len(held_res) > 2 else held_res[1]
    res = dict(base=held_res[0], round1_best=held_res[1], cands=held_res[2:], best=best,
               train_top=[dict(prompt=p, margin=m) for m, p in new[:10]],
               best_beats_base=best['margin'] > held_res[0]['margin'] and best['s'] != base,
               best_beats_round1=best['margin'] > held_res[1]['margin'])
    json.dump(res, open(OUT / 'result.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    for name, r in [('base', held_res[0]), ('round1', held_res[1])] + [('cand', r) for r in held_res[2:]]:
        print(f'HELD {name} margin {r["margin"]:+.4f} (dev {r["margin_dev"]:+.4f}, STaR {r["margin_star"]:+.4f}) '
              f'proj {r["proj"]:+.3f}: {join(r["s"])}', flush=True)
    print('GA2_DONE best_beats_base', res['best_beats_base'], 'best_beats_round1', res['best_beats_round1'], flush=True)
    if a.no_gen or not (res['best_beats_base'] and res['best_beats_round1']):
        return
    from gen_dev import run
    prompt = join(best['s'])
    path = OUT / 'dev_answers_ga2_best.jsonl'
    base_ans = {json.loads(l)['id']: l for l in open(L / 'dev_answers_base.jsonl', encoding='utf-8')}
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
    ai_rows = []
    with open(path, 'a', encoding='utf-8') as f:
        for k in base_ans:
            r = rows[k]
            s = r['messages'][0]['content']
            if 'Stop as soon as the question is answered' in s and ANCHOR in s:
                ai_rows.append(dict(r, messages=with_prompt(r, prompt)))
            elif k not in done:
                f.write(base_ans[k].rstrip('\n') + '\n')
    run(model, tok, ai_rows, str(path))
    print('GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
