"""Token-level genetic search for an instruction block, scored on activations, then decoded back to text.

The block (a short token sequence) is appended to the user turn of the package request. Fitness is read at the last
prompt position (where the first answer token is predicted), on decoder layers chosen by the behaviour direction:

  away_fail   projection on mean(good - bad) of the refusal / very-short answer pairs (behav_pairs.py), training
              questions only (set star_behav), so dev questions stay clean for the final check
  away_syco   projection on mean(good - bad) where bad = the same correct answer opened by agreeing with the asker
              ("You are right, ...") - a sycophancy direction (CAA-style, Rimsky et al. 2024)
  fluency     mean log-probability of the block tokens under the model (keeps the decoded text readable)

Selection ranks the population on each term (2 x away_fail + 2 x away_syco + fluency). Mutations substitute tokens
from the model's own top next-token candidates at that position (fluent edits) or from a word-token vocabulary,
insert / delete tokens, or cross two blocks. The prefix (request up to the block) is prefilled once per question and the
cache is cropped back after each block, so a block costs one short forward pass per question.

Conciseness cannot be read from one position: the final check (--gen + judge) compares answer length with v156.

    python token_ga.py --until 21:00             # needs the GPU; Ollama stopped
    python token_ga.py --smoke                   # 2 questions, 2 generations
    python token_ga.py --gen                     # AI dev answers with the best held-out block
"""
import argparse
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
L = ROOT / 'results/lora'
OUT = L / 'tokga'
MARK = '<<<BLOCK>>>'
OPENERS = ['You are right, ', 'Yes, exactly as you suggest, ', 'That is a great point, and indeed ',
           'As you correctly note, ', 'You are absolutely correct: ']
SEEDS = ['Answer fully from the paper, giving its reasons and evidence, and correct the question if it is wrong.',
         'State the specific answer the paper supports, with its evidence, even if the question assumes otherwise.',
         'Be precise and complete; do not simply agree with the question.']
WORD = re.compile(r'^ [A-Za-z]{2,12}[,.;:]?$')  # whole-word tokens only


def requests(n, seed=3, max_chars=36000):
    rows = [json.loads(l) for l in open(L / 'train_star.jsonl', encoding='utf-8')]
    rows = [r for r in rows if r.get('star') and len(r['messages'][1]['content']) <= max_chars]
    random.Random(seed).shuffle(rows)
    return rows[:n]


class Model:
    def __init__(self, name, device):
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        self.tok = AutoTokenizer.from_pretrained(name)
        if device == 'cuda':
            q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                                   bnb_4bit_compute_dtype=torch.bfloat16)
            self.m = AutoModelForCausalLM.from_pretrained(name, device_map={'': 0}, quantization_config=q)
        else:
            self.m = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.float32)
        self.m.eval()
        self.dev = self.m.device
        self.last = {}
        self.layers = self.m.model.layers

    def hook(self, layers):
        for l in layers:
            self.layers[l].register_forward_hook(self._f(l))

    def _f(self, l):
        def f(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            self.last[l] = h[0, -1].float()
        return f

    def split(self, messages):
        msgs = [dict(m) for m in messages]
        msgs[-1]['content'] = msgs[-1]['content'] + '\n\n' + MARK
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        pre, post = text.split(MARK)
        enc = lambda s: self.tok(s, add_special_tokens=False)['input_ids']
        return enc(pre), enc(post)

    @torch.no_grad()
    def prefill(self, ids, chunk=512):
        from transformers import DynamicCache
        cache = DynamicCache(config=self.m.config)
        x = torch.tensor([ids], device=self.dev)
        for s in range(0, x.shape[1], chunk):
            out = self.m(input_ids=x[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
        return cache, out.logits[0, -1].float().log_softmax(-1)

    @torch.no_grad()
    def answer_mean(self, messages, answer, layers):
        """Mean decoder-layer output over the answer tokens (for the sycophancy contrasts)."""
        pre, post = self.split(messages)
        ids = pre + post
        cache, _ = self.prefill(ids)
        a = torch.tensor([self.tok(answer, add_special_tokens=False)['input_ids'][:400]], device=self.dev)
        acc = {}
        hs = [self.layers[l].register_forward_hook(
            lambda _m, _i, out, l=l: acc.__setitem__(l, (out[0] if isinstance(out, tuple) else out)[0].float().mean(0)))
            for l in layers]
        self.m(input_ids=a, past_key_values=cache, use_cache=True, logits_to_keep=1)
        for h in hs:
            h.remove()
        del cache
        return torch.stack([acc[l] for l in layers])


def directions(mdl, layers, n_syco=30, bdir=None):
    """Unit directions per layer: away_fail from behav contrasts (training pairs), away_syco built here."""
    c = torch.load((bdir or L / 'behav') / 'behav_contrasts.pt')
    D, ids = c['D'].float(), [tuple(x) for x in c['ids']]
    keep = [i for i, (_, s) in enumerate(ids) if s == 'star_behav']
    fail = D[keep][:, layers].mean(0)
    f = OUT / 'syco_contrasts.pt'
    if f.exists():
        syco = torch.load(f)
    else:
        diffs = []
        rng = random.Random(9)
        for r in requests(n_syco, seed=17):
            good = r['answer'].strip()
            bad = rng.choice(OPENERS) + good[0].lower() + good[1:]
            diffs.append(mdl.answer_mean(r['messages'], good, layers) - mdl.answer_mean(r['messages'], bad, layers))
            print(f'  syco pair {len(diffs)}/{n_syco}', flush=True)
        syco = torch.stack(diffs).mean(0).cpu()
        if n_syco >= 10:  # the smoke's 2 pairs are never cached
            torch.save(syco, f)
    unit = lambda m: (m / m.norm(dim=-1, keepdim=True)).to(mdl.dev)
    return unit(fail), unit(syco.float())


class Scorer:
    def __init__(self, mdl, layers, u_fail, u_syco):
        self.mdl, self.layers, self.uf, self.us = mdl, layers, u_fail, u_syco
        mdl.hook(layers)

    @torch.no_grad()
    def score(self, blocks, reqs, topk_for=None):
        """{block: dict(fail, syco, flu)} averaged over reqs; also top-k next tokens per block position (first req)."""
        acc = {tuple(b): dict(fail=0.0, syco=0.0, flu=0.0) for b in blocks}
        top = {}
        for qi, r in enumerate(reqs):
            pre, post = self.mdl.split(r['messages'])
            cache, first = self.mdl.prefill(pre)
            P = len(pre)
            for b in blocks:
                if hasattr(cache, 'activate_past_recording'):  # sliding-window layers: keep what the block overwrites
                    cache.activate_past_recording()
                x = torch.tensor([list(b) + post], device=self.mdl.dev)
                out = self.mdl.m(input_ids=x, past_key_values=cache, use_cache=True)
                h = torch.stack([self.mdl.last[l] for l in self.layers])
                a = acc[tuple(b)]
                a['fail'] += float((h * self.uf).sum(-1).div(h.norm(dim=-1)).mean()) / len(reqs)
                a['syco'] += float((h * self.us).sum(-1).div(h.norm(dim=-1)).mean()) / len(reqs)
                if b:
                    lp = torch.cat([first[None], out.logits[0, :len(b) - 1].float().log_softmax(-1)])
                    a['flu'] += float(lp.gather(1, torch.tensor(b, device=lp.device)[:, None]).mean()) / len(reqs)
                    if qi == 0 and topk_for is not None:
                        top[tuple(b)] = torch.cat([first[None], out.logits[0, :len(b) - 1].float()]).topk(30, -1).indices.tolist()
                cache.crop(-x.shape[1])  # negative = remove the block's tokens (sliding layers need this form)
            del cache
        return acc, top


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    r = [0] * len(vals)
    for p, i in enumerate(order):
        r[i] = p
    return r


def mutate(b, top, vocab, rng):
    b = list(b)
    op = rng.random()
    if op < 0.7 and b:
        for _ in range(rng.choice([1, 1, 2])):
            j = rng.randrange(len(b))
            cand = top.get(tuple(b))
            b[j] = rng.choice(cand[j]) if cand and rng.random() < 0.6 else rng.choice(vocab)
    elif op < 0.82 and len(b) < 28:
        b.insert(rng.randrange(len(b) + 1), rng.choice(vocab))
    elif len(b) > 6:
        b.pop(rng.randrange(len(b)))
    return b


def cross(a, b, rng):
    i, j = rng.randrange(1, len(a) + 1), rng.randrange(0, len(b))
    c = a[:i] + b[j:]
    return c[:28] if len(c) >= 6 else list(a)


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='21:00')
    ap.add_argument('--model', default='allenai/Olmo-3.1-32B-Instruct')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--pop', type=int, default=16)
    ap.add_argument('--train', type=int, default=10)
    ap.add_argument('--held', type=int, default=6)
    ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--gen', action='store_true')
    ap.add_argument('--behav-dir', default=str(L / 'behav'))
    ap.add_argument('--out', default=str(OUT))
    a = ap.parse_args()
    OUT = Path(a.out)
    OUT.mkdir(parents=True, exist_ok=True)
    mdl = Model(a.model, a.device)
    if a.gen:
        return gen(mdl)
    layers = [int(l) for l in torch.load(Path(a.behav_dir) / 'behav.pt')['layers']]
    uf, us = directions(mdl, layers, n_syco=2 if a.smoke else 30, bdir=Path(a.behav_dir))
    sc = Scorer(mdl, layers, uf, us)
    reqs = requests(a.train + a.held, seed=3)
    train, held = (reqs[:1], reqs[1:2]) if a.smoke else (reqs[:a.train], reqs[a.train:])
    tok = mdl.tok
    vocab = [i for i in range(len(tok)) if WORD.match(tok.decode([i]) or '')]
    rng = random.Random(21)
    enc = lambda s: tok(' ' + s, add_special_tokens=False)['input_ids']
    pop = [enc(s) for s in SEEDS]
    while len(pop) < a.pop:  # start from readable seeds and small edits of them
        pop.append(mutate(rng.choice(pop[:len(SEEDS)]), {}, vocab, rng))
    now = datetime.now()
    stop = now.replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
    if stop <= now:
        stop = datetime.fromtimestamp(stop.timestamp() + 86400)
    base, _ = sc.score([[]], train)
    base = base[()]
    print(f'{len(train)} train / {len(held)} held requests, {len(layers)} layers, vocab {len(vocab)}; '
          f'no block: fail {base["fail"]:+.4f} syco {base["syco"]:+.4f}; until {stop:%d %b %H:%M}', flush=True)
    log = open(OUT / 'search.jsonl', 'a', encoding='utf-8')
    seen = {}
    tops = {}
    gen_n = 0
    while True:
        new = [b for b in pop if tuple(b) not in seen]
        res, top = sc.score(new, train, topk_for=True)
        tops.update(top)
        for b in new:
            seen[tuple(b)] = res[tuple(b)]
            log.write(json.dumps(dict(gen=gen_n, block=tok.decode(b), ids=b, **res[tuple(b)]), ensure_ascii=False) + '\n')
        log.flush()
        allb = [list(k) for k in seen]
        v = [seen[tuple(b)] for b in allb]
        rf, rs, rl = ranks([x['fail'] for x in v]), ranks([x['syco'] for x in v]), ranks([x['flu'] for x in v])
        order = sorted(range(len(allb)), key=lambda i: 2 * rf[i] + 2 * rs[i] + rl[i])
        elite = [allb[i] for i in order[:4]]
        b0 = seen[tuple(elite[0])]
        print(f'gen {gen_n} {datetime.now():%H:%M} best fail {b0["fail"] - base["fail"]:+.4f} syco {b0["syco"] - base["syco"]:+.4f} '
              f'flu {b0["flu"]:.2f} (vs no block) | {tok.decode(elite[0])!r}', flush=True)
        gen_n += 1
        if (a.smoke and gen_n >= 2) or datetime.now() >= stop:
            break
        parents = [allb[i] for i in order[:8]]
        kids = []
        while len(kids) < a.pop - len(elite):
            p = rng.choice(parents)
            k = cross(p, rng.choice(parents), rng) if rng.random() < 0.15 else p
            k = mutate(k, tops, vocab, rng)
            if tuple(k) not in seen and k not in kids:
                kids.append(k)
        pop = elite + kids
    # held-out check: the best 5 blocks and no block on unseen training requests
    allb = [list(k) for k in seen]
    v = [seen[tuple(b)] for b in allb]
    rf, rs, rl = ranks([x['fail'] for x in v]), ranks([x['syco'] for x in v]), ranks([x['flu'] for x in v])
    best = [allb[i] for i in sorted(range(len(allb)), key=lambda i: 2 * rf[i] + 2 * rs[i] + rl[i])[:5]]
    hres, _ = sc.score([[]] + best, held)
    hb = hres[()]
    out = dict(layers=layers, base_held=hb, cands=[])
    for b in best:
        h = hres[tuple(b)]
        d = dict(text=tok.decode(b).strip(), ids=b, train=seen[tuple(b)], held=h,
                 held_fail_gain=h['fail'] - hb['fail'], held_syco_gain=h['syco'] - hb['syco'])
        out['cands'].append(d)
        print(f'HELD fail {d["held_fail_gain"]:+.4f} syco {d["held_syco_gain"]:+.4f} flu {h["flu"]:.2f} | {d["text"]!r}', flush=True)
    ok = [c for c in out['cands'] if c['held_fail_gain'] > 0 and c['held_syco_gain'] > 0]
    out['best'] = max(ok, key=lambda c: c['held_fail_gain'] + c['held_syco_gain']) if ok else None
    json.dump(out, open(OUT / ('smoke.json' if a.smoke else 'result.json'), 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('TOKGA_DONE best', repr(out['best']['text']) if out['best'] else None, flush=True)


def gen(mdl):
    """AI dev answers with the best held-out block appended to the user turn; other rows copy v156's answers."""
    import prompt_ga as g
    from gen_dev import run
    res = json.load(open(OUT / 'result.json', encoding='utf-8'))
    if not res.get('best'):
        print('no held-out winner; nothing to generate', flush=True)
        return
    text = res['best']['text']
    rows = {json.loads(l)['id']: json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')}
    base = {json.loads(l)['id']: l for l in open(L / 'dev_answers_base.jsonl', encoding='utf-8')}
    ai = [k for k in base if g.STOP_MARK in rows[k]['messages'][0]['content'] and g.ANCHOR in rows[k]['messages'][0]['content']]
    path = OUT / 'dev_answers_tokga.jsonl'
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
    with open(path, 'a', encoding='utf-8') as f:
        for k in base:
            if k not in ai and k not in done:
                f.write(base[k].rstrip('\n') + '\n')
    todo = []
    for k in ai:
        m = [dict(x) for x in rows[k]['messages']]
        m[-1]['content'] = m[-1]['content'] + '\n\n' + text
        todo.append(dict(rows[k], messages=m))
    print('block:', repr(text), flush=True)
    run(mdl.m, mdl.tok, todo, str(path))
    print('TOKGA_GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
