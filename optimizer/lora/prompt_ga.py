"""Genetic search over the AI system prompt, scored from the model's own activations instead of generated answers.

For each dev question the graded variants (base, steering runs) gave at least one CORRECT and one WRONG answer
(36 questions once the adapter answers, a different style, are left out). A candidate system prompt is scored with teacher forcing, no generation:

  margin = mean log p(correct answer | prompt) - mean log p(wrong answer | prompt)   (per token, same context)
  proj   = projection of the residual stream at the last prompt token onto the RAGTruth "faithful" direction
           (steer_rt.pt, 16 layers, each divided by its CAA norm): how far the prompt alone puts the model in the
           state that steering pushed it towards.

Selection ranks candidates by 2 x rank(margin) + rank(proj) on a training split of the pairs; the best few are then
re-scored on the held-out pairs, and if the best beats the current prompt there, it answers every AI dev question
(greedy, as the package) for an ordinary judged comparison.

Prompts are lists of sentences: the current v156 sentences plus a pool written from the known failure modes;
mutations delete / insert / replace / swap sentences, crossover splices two parents. The anchor "Keep the answer
under 150 words." always ends the prompt, and any calculation/derive text after it in a request is kept.

    python prompt_ga.py --until 03:00 [--pop 8] [--train 20]
Restartable: every scored prompt is cached in results/lora/prompt_ga/scores.jsonl.
"""
import argparse
import copy
import glob
import json
import random
import time
from datetime import datetime
from pathlib import Path

import torch

L = Path(__file__).resolve().parents[2] / 'results/lora'
OUT = L / 'prompt_ga'
ANCHOR = 'Keep the answer under 150 words.'
STOP_MARK = 'Stop as soon as the question is answered'
POOL = [
    'You are a careful reviewer of research papers.',
    'You are an expert scientist answering questions about the research paper in the context.',
    "Answer from the provided context; where the paper states the answer, use its exact terms and numbers.",
    "If the question asks why, give the paper's stated reason or mechanism, not a general one.",
    "If the question asks for the authors' view or a reviewer-style judgement, answer as the paper's authors would, "
    "citing what the paper shows.",
    'When the question refers to a figure or table, read the values from its caption and the surrounding text.',
    'Name the specific method, dataset or quantity the paper uses, not a generic description.',
    'If the context only partly answers the question, give what it supports and say briefly what is not stated.',
    "Prefer the paper's main result over side remarks.",
    'When comparing, state both sides and the direction of the difference.',
    'Check each number against the context before writing it.',
    'Put the single most important fact in the first sentence.',
    'Do not hedge when the context is explicit.',
    'If the question is a yes/no question, start with Yes or No.',
    'Do not answer a different, easier question than the one asked.',
]


def sentences(text):
    """Split the prompt into sentences (the prompt has no abbreviations with full stops)."""
    out, cur = [], ''
    for part in text.replace('. ', '.\n').split('\n'):
        cur = (cur + ' ' + part).strip() if cur.count('"') % 2 else part.strip()
        if cur and cur.count('"') % 2 == 0:
            out.append(cur)
            cur = ''
    return out


def join(sents):
    return ' '.join(sents + [ANCHOR])


def load_pairs():
    """One (correct, wrong) answer pair per question that the graded non-adapter variants split on."""
    rows = {json.loads(l)['id']: json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')}
    good, bad = {}, {}
    files = sorted(f for f in glob.glob(str(L / 'dev_answers_*.routed.judged.json')) if 'adapter' not in f)
    for f in files:  # base first, so the base answer is preferred on its side
        for k, v in json.load(open(f, encoding='utf-8')).items():
            side = good if v['ok'] else bad
            side.setdefault(k, v['answer'])
    pairs = []
    for k in sorted(set(good) & set(bad)):
        sys_ = rows[k]['messages'][0]['content']
        if STOP_MARK in sys_ and ANCHOR in sys_:
            pairs.append(dict(id=k, row=rows[k], good=good[k], bad=bad[k]))
    return pairs, rows


def with_prompt(row, prompt):
    """The request with the AI prompt replaced up to and including the anchor; any text after it is kept."""
    s = row['messages'][0]['content']
    tail = s.split(ANCHOR, 1)[1]
    m = copy.deepcopy(row['messages'])
    m[0]['content'] = prompt + tail
    return m


class Scorer:
    def __init__(self, model, tok, steer):
        self.model, self.tok = model, tok
        d = torch.load(steer)
        v = d['vectors'].float()
        self.dirs = (v / v.norm(dim=1, keepdim=True)).to(0)
        self.norms = d['norms'].float().to(0)
        layers = model.model.layers
        self.last = {}
        for i, l in enumerate(d['layers']):
            layers[l].register_forward_hook(self._hook(i))

    def _hook(self, i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            self.last[i] = h[0, -1].float()
        return f

    @torch.no_grad()
    def logp(self, cache, first_logits, ids):
        """Mean log-probability per token of `ids` continuing the cached prefix."""
        out = self.model(input_ids=ids, past_key_values=cache, use_cache=True)
        logits = torch.cat([first_logits, out.logits[0, :-1].float()], 0)
        lp = torch.log_softmax(logits, -1).gather(1, ids[0].unsqueeze(1)).squeeze(1)
        return float(lp.mean())

    @torch.no_grad()
    def pair(self, messages, good, bad, chunk=512):
        from transformers import DynamicCache
        prompt = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = self.tok(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(0)
        cache = DynamicCache(config=self.model.config)
        for s in range(0, ids.shape[1], chunk):
            out = self.model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
        first = out.logits[0, -1:].float()
        proj = float(torch.stack([self.last[i] @ self.dirs[i] / self.norms[i] for i in range(len(self.dirs))]).mean())
        res = []
        for ans in (good, bad):
            a = self.tok(ans, return_tensors='pt', add_special_tokens=False)['input_ids'][:, :400].to(0)
            res.append(self.logp(copy.deepcopy(cache), first, a))
        del cache
        return res[0] - res[1], proj

    def score(self, prompt, pairs):
        m, p = [], []
        for x in pairs:
            a, b = self.pair(with_prompt(x['row'], prompt), x['good'], x['bad'])
            m.append(a)
            p.append(b)
        return sum(m) / len(m), sum(p) / len(p)


def mutate(s, rng):
    s = list(s)
    op = rng.choice(['insert', 'insert', 'replace', 'delete', 'swap'])
    unused = [x for x in POOL if x not in s]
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


def cross(a, b, rng):
    i, j = rng.randrange(1, len(a) + 1), rng.randrange(1, len(b) + 1)
    out = []
    for x in a[:i] + b[j:]:
        if x not in out:
            out.append(x)
    return out if len(out) >= 3 else list(a)


def rank(vals, key):
    order = sorted(range(len(vals)), key=lambda i: -vals[i][key])
    r = [0] * len(vals)
    for pos, i in enumerate(order):
        r[i] = pos
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='03:00', help='stop the search at this local time (HH:MM, next occurrence)')
    ap.add_argument('--pop', type=int, default=8)
    ap.add_argument('--train', type=int, default=20)
    ap.add_argument('--steer', default=str(L / 'steer_rt.pt'))
    ap.add_argument('--smoke', action='store_true', help='score the current prompt on 2 pairs and exit')
    ap.add_argument('--no-gen', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    stop = now.replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if stop <= now:
        stop = datetime.fromtimestamp(stop.timestamp() + 86400)
    pairs, rows = load_pairs()
    rng = random.Random(0)
    rng.shuffle(pairs)
    train, held = pairs[:a.train], pairs[a.train:]
    print(f'{len(pairs)} pairs: {len(train)} train, {len(held)} held out; search until {stop:%d %b %H:%M}', flush=True)
    base_text = rows[train[0]['id']]['messages'][0]['content'].split(ANCHOR, 1)[0]
    base = sentences(base_text)
    assert join(base) == base_text + ANCHOR, (join(base), base_text)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from gen_dev import MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    sc = Scorer(model, tok, a.steer)
    if a.smoke:
        t0 = time.time()
        print('smoke', sc.score(join(base), train[:2]), f'{(time.time() - t0) / 2:.1f}s per pair',
              f'peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
        return

    cache_f = OUT / 'scores.jsonl'
    seen = {}
    if cache_f.exists():
        for l in open(cache_f, encoding='utf-8'):
            r = json.loads(l)
            seen[(r['split'], r['prompt'])] = (r['margin'], r['proj'])

    def fit(s, split='train'):
        p = join(s)
        if (split, p) not in seen:
            t0 = time.time()
            m, pr = sc.score(p, train if split == 'train' else held)
            seen[(split, p)] = (m, pr)
            with open(cache_f, 'a', encoding='utf-8') as f:
                f.write(json.dumps(dict(split=split, prompt=p, margin=m, proj=pr, seconds=round(time.time() - t0)),
                                   ensure_ascii=False) + '\n')
            print(f'  [{split}] margin {m:+.4f} proj {pr:+.3f} ({time.time() - t0:.0f}s) n={len(s)}', flush=True)
        m, pr = seen[(split, p)]
        return dict(s=s, margin=m, proj=pr)

    popu = [fit(base)] + [fit(mutate(base, rng)) for _ in range(a.pop - 1)]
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
            child = cross(p1['s'], p2['s'], rng) if rng.random() < 0.4 else list(p1['s'])
            child = mutate(child, rng)
            kids.append(fit(child))
        popu = elite + kids

    # held-out check: the base prompt and the best four distinct training prompts
    allt = sorted({k[1]: v for k, v in seen.items() if k[0] == 'train'}.items(), key=lambda kv: -kv[1][0])
    cands = [base] + [sentences(p.split(ANCHOR)[0].strip()) for p, _ in allt[:4] if p != join(base)]
    held_res = [fit(c, 'held') for c in cands]
    res = dict(base=held_res[0], cands=held_res[1:], train_top=[dict(prompt=p, margin=v[0], proj=v[1]) for p, v in allt[:10]])
    best = max(held_res[1:], key=lambda r: r['margin']) if len(held_res) > 1 else held_res[0]
    res['best'] = best
    res['best_beats_base'] = best['margin'] > held_res[0]['margin'] and best['s'] != base
    json.dump(res, open(OUT / 'result.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('HELD base', held_res[0]['margin'], held_res[0]['proj'], flush=True)
    for r in held_res[1:]:
        print('HELD cand', r['margin'], r['proj'], join(r['s']), flush=True)
    print('GA_DONE best_beats_base', res['best_beats_base'], flush=True)
    if a.no_gen or not res['best_beats_base']:
        return
    # answer every dev request with the best prompt on AI requests (others copy the base answer), as the package does
    from gen_dev import run
    prompt = join(best['s'])
    path = OUT / 'dev_answers_ga_best.jsonl'
    base_ans = {json.loads(l)['id']: l for l in open(L / 'dev_answers_base.jsonl', encoding='utf-8')}
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
    ai_rows = []
    with open(path, 'a', encoding='utf-8') as f:
        for k in base_ans:
            r = rows[k]
            s = r['messages'][0]['content']
            if STOP_MARK in s and ANCHOR in s:
                ai_rows.append(dict(r, messages=with_prompt(r, prompt)))
            elif k not in done:
                f.write(base_ans[k].rstrip('\n') + '\n')
    run(model, tok, ai_rows, str(path))
    print('GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
