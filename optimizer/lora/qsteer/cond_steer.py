"""Activation-conditioned steering test (CAST-style, Lee et al. ICLR 2025), scored by teacher-forced margins.

Hand-typed question routing selected noise (offline_types.py). Here the condition is the model's own state: steer a
question only when its unsteered prompt pass looks a certain way. Per contrast pair (36 dev + 107 STaR; correct vs
wrong answer to the same request) one unsteered prefill gives
  margin under each steering option (mean log p(correct) - mean log p(wrong) per token):
    base                 no steering
    rt_a{m}              RAGTruth residual vector (steer_rt.pt), strength m x CAA norm, answer tokens only
    rt_all0.5            the same at every position, prompt included (as the earlier dev runs; one extra prefill)
    gcad{c}              GCAD gated attention steering (gcad/gcad_vectors.pt), answer tokens only, if present
  condition signals from the unsteered prefill (last prompt token):
    sig_rt    projection on the RAGTruth direction / CAA norm, mean over its layers (as the prompt search's proj)
    sig_gcad  GCAD gate input (d - mu) / sd, mean over its layers
A policy = (option, signal, side, threshold quantile): steer when the signal is below (or above) the threshold.
It is chosen on the training pairs (dev 20 + STaR 67) and judged once on the held-out pairs (dev 16 + STaR 40),
against no steering and against always steering with the same option. Margins only: a winner still needs
generated answers and the judge before anything is built.

    python cond_steer.py [--until HH:MM]     # GPU, writes results/lora/qsteer/pairs.jsonl (restartable)
    python cond_steer.py --analyze           # CPU, policies from pairs.jsonl -> result.json
"""
import argparse
import copy
import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from prompt_ga import ANCHOR, L, join, load_pairs, sentences, with_prompt  # noqa: E402

OUT = L / 'qsteer'
RT_M = (0.25, 0.5, 1.0)
GC_C = (1.0, 2.0, 3.5)
QUANTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def answer_prompt():
    """The AI prompt that would ship: round 2's winner, else round 1's, else v156's (None = keep the request's)."""
    for f, ok in ((L / 'prompt_ga2/result.json', lambda r: r.get('best_beats_base') and r.get('best_beats_round1')),
                  (L / 'prompt_ga/result.json', lambda r: r.get('best_beats_base'))):
        if f.exists():
            r = json.load(open(f, encoding='utf-8'))
            if ok(r):
                return join(r['best']['s']), f.parent.name
    return None, 'v156'


def all_pairs():
    from prompt_ga2 import load_star
    dev, _ = load_pairs()
    random.Random(0).shuffle(dev)  # same split as the prompt search
    star = load_star()
    random.Random(1).shuffle(star)
    out = []
    for i, x in enumerate(dev):
        out.append(dict(x, part='dev', split='train' if i < 20 else 'held'))
    for i, x in enumerate(star):
        out.append(dict(x, part='star', split='held' if 40 <= i < 80 else 'train'))
    return out


class Steering:
    def __init__(self, model, rt_path, gcad_path):
        self.model = model
        self.dev = next(model.parameters()).device
        layers = model.model.layers
        d = torch.load(rt_path)
        self.rt_layers = list(d['layers'])
        v = d['vectors'].float()
        self.rt_unit = (v / v.norm(dim=1, keepdim=True)).to(self.dev)
        self.rt_norm = d['norms'].float().to(self.dev)
        self.mode, self.m, self.capture = None, 0.0, False
        self.last_rt = {}
        for i, l in enumerate(self.rt_layers):
            layers[l].register_forward_hook(self._rt_hook(i))
        self.gc = None
        if gcad_path.exists():
            import gcad as G
            g = torch.load(gcad_path)
            G.LAYERS = list(g['layers'])
            self.gc = G.Gcad(model)
            self.gc.delta = {l: t.float().to(self.dev) for l, t in zip(g['layers'], g['delta'])}
            self.gc.unit = {l: t / t.norm() for l, t in self.gc.delta.items()}
            self.gc.mu = dict(zip(g['layers'], map(float, g['mu'])))
            self.gc.sd = dict(zip(g['layers'], map(float, g['sd'])))
            self.last_gc = {}
            for l in g['layers']:
                layers[l].post_attention_layernorm.register_forward_hook(self._gc_sig(l))

    def _rt_hook(self, i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if self.capture:
                self.last_rt[i] = h[0, -1].float()
            if self.mode == 'rt' and self.m:
                add = (self.m * self.rt_norm[i] * self.rt_unit[i]).to(h.dtype)
                return (h + add,) + tuple(out[1:]) if isinstance(out, tuple) else h + add
            return None
        return f

    def _gc_sig(self, l):
        def f(_m, _inp, out):
            if self.capture:
                self.last_gc[l] = (float(out[0, -1].float() @ self.gc.unit[l]) - self.gc.mu[l]) / self.gc.sd[l]
            return None
        return f

    def set(self, mode=None, m=0.0):
        self.mode, self.m = mode, m
        if self.gc is not None:
            self.gc.mode, self.gc.c = ('steer', m) if mode == 'gcad' else (None, 0.0)


@torch.no_grad()
def prefill(model, tok, messages, chunk=512):
    from transformers import DynamicCache
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(model.device)
    cache = DynamicCache(config=model.config)
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, out.logits[0, -1:].float()


@torch.no_grad()
def logp(model, cache, first, ids):
    out = model(input_ids=ids, past_key_values=cache, use_cache=True)
    logits = torch.cat([first, out.logits[0, :-1].float()], 0)
    return float(torch.log_softmax(logits, -1).gather(1, ids[0].unsqueeze(1)).squeeze(1).mean())


def margin(model, st, cache, first, good, bad, mode, m):
    st.set(mode, m)
    try:
        return logp(model, copy.deepcopy(cache), first, good) - logp(model, copy.deepcopy(cache), first, bad)
    finally:
        st.set()


def score(a):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from gen_dev import MODEL
    OUT.mkdir(parents=True, exist_ok=True)
    stop = None
    if a.until:
        now = datetime.now()
        stop = now.replace(hour=int(a.until[:2]), minute=int(a.until[3:]), second=0)
        if stop <= now:
            stop = datetime.fromtimestamp(stop.timestamp() + 86400)
    prompt, src = answer_prompt()
    pairs = all_pairs()
    print(f'{len(pairs)} pairs ({sum(p["split"] == "train" for p in pairs)} train); answer prompt from {src}', flush=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    st = Steering(model, L / 'steer_rt.pt', L / 'gcad/gcad_vectors.pt')
    print('GCAD vectors', 'present' if st.gc is not None else 'absent', flush=True)
    path = OUT / 'pairs.jsonl'
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
    for n, x in enumerate(pairs, 1):
        if x['id'] in done:
            continue
        if stop and datetime.now() > stop:
            print('time limit reached', flush=True)
            break
        t0 = time.time()
        msgs = with_prompt(x['row'], prompt) if prompt else x['row']['messages']
        ids = lambda t: tok(t, return_tensors='pt', add_special_tokens=False)['input_ids'][:, :400].to(model.device)
        good, bad = ids(x['good']), ids(x['bad'])
        st.capture = True
        cache, first = prefill(model, tok, msgs)
        st.capture = False
        sig_rt = float(torch.stack([st.last_rt[i] @ st.rt_unit[i] / st.rt_norm[i]
                                    for i in range(len(st.rt_layers))]).mean())
        rec = dict(id=x['id'], part=x['part'], split=x['split'], sig_rt=sig_rt, m={})
        if st.gc is not None:
            rec['sig_gcad'] = sum(st.last_gc.values()) / len(st.last_gc)
        rec['m']['base'] = margin(model, st, cache, first, good, bad, None, 0.0)
        for m in RT_M:
            rec['m'][f'rt_a{m:g}'] = margin(model, st, cache, first, good, bad, 'rt', m)
        if st.gc is not None:
            for c in GC_C:
                rec['m'][f'gcad{c:g}'] = margin(model, st, cache, first, good, bad, 'gcad', c)
        del cache
        st.set('rt', 0.5)  # every position, prompt included
        try:
            cache2, first2 = prefill(model, tok, msgs)
            rec['m']['rt_all0.5'] = logp(model, copy.deepcopy(cache2), first2, good) - \
                logp(model, copy.deepcopy(cache2), first2, bad)
        finally:
            st.set()
        del cache2
        with open(path, 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
        if n <= 3 or n % 20 == 0:
            print(f'  pair {n}/{len(pairs)} {time.time() - t0:.0f}s  ' +
                  ' '.join(f'{k} {v:+.3f}' for k, v in rec['m'].items()), flush=True)
    print('PAIRS_DONE', flush=True)


def analyze():
    recs = [json.loads(l) for l in open(OUT / 'pairs.jsonl', encoding='utf-8')]
    tr = [r for r in recs if r['split'] == 'train']
    he = [r for r in recs if r['split'] == 'held']
    opts = [k for k in recs[0]['m'] if k != 'base']
    sigs = [s for s in ('sig_rt', 'sig_gcad') if s in recs[0]]

    def gain(rs, opt, sig=None, side=None, thr=None):
        """Mean margin change vs base when steering with opt under the condition (None = always)."""
        g = []
        for r in rs:
            on = sig is None or (r[sig] < thr if side == 'below' else r[sig] > thr)
            g.append((r['m'][opt] - r['m']['base']) if on else 0.0)
        return (sum(g) / len(g) if g else 0.0), g

    def quant(rs, sig, q):
        v = sorted(r[sig] for r in rs)
        return v[min(len(v) - 1, int(q * len(v)))]

    pols = []
    for opt in opts:
        pols.append(dict(opt=opt, sig=None, side=None, q=None, thr=None, train=gain(tr, opt)[0]))
        for sig in sigs:
            for side in ('below', 'above'):
                for q in QUANTS:
                    thr = quant(tr, sig, q)
                    pols.append(dict(opt=opt, sig=sig, side=side, q=q, thr=thr, train=gain(tr, opt, sig, side, thr)[0]))
    pols.sort(key=lambda p: -p['train'])
    best = pols[0]
    res = dict(pairs=len(recs), train=len(tr), held=len(he), top_train=pols[:8])
    hm, hg = gain(he, best['opt'], best['sig'], best['side'], best['thr'])
    am, ag = gain(he, best['opt'])
    res['best'] = dict(best, held=hm, held_always=am, held_better=sum(x > 0 for x in hg), held_worse=sum(x < 0 for x in hg),
                       held_dev=gain([r for r in he if r['part'] == 'dev'], best['opt'], best['sig'], best['side'], best['thr'])[0],
                       held_star=gain([r for r in he if r['part'] == 'star'], best['opt'], best['sig'], best['side'], best['thr'])[0])
    res['always_held'] = {o: gain(he, o)[0] for o in opts}
    res['wins'] = hm > 0 and hm > am and best['sig'] is not None
    json.dump(res, open(OUT / 'result.json', 'w', encoding='utf-8'), indent=1)
    print(f'{len(recs)} pairs: train {len(tr)}, held {len(he)}')
    print('always-on, held-out mean margin change vs no steering:',
          ' '.join(f'{o} {v:+.4f}' for o, v in res['always_held'].items()))
    print('best policies on train:')
    for p in pols[:8]:
        cond = 'always' if p['sig'] is None else f'{p["sig"]} {p["side"]} q{p["q"]:g}'
        print(f'  {p["opt"]:10s} {cond:22s} train {p["train"]:+.4f}')
    b = res['best']
    cond = 'always' if b['sig'] is None else f'{b["sig"]} {b["side"]} q{b["q"]:g}'
    print(f'HELD best {b["opt"]} {cond}: {b["held"]:+.4f} (dev {b["held_dev"]:+.4f}, STaR {b["held_star"]:+.4f}); '
          f'always {b["held_always"]:+.4f}; pairs better {b["held_better"]} / worse {b["held_worse"]}')
    print('COND_DONE wins', res['wins'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--until', default='')
    ap.add_argument('--analyze', action='store_true')
    a = ap.parse_args()
    if not a.analyze:
        score(a)
    analyze()


if __name__ == '__main__':
    main()
