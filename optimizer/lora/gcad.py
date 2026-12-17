"""GCAD-style gated attention steering for the AI reader (after "Prompt-Activation Duality", arXiv 2605.10664).

The paper finds that a system prompt acts mainly through attention, and steers there: the vector is the difference of
mean ATTENTION outputs (over response tokens) between a positive and a negative system prompt, added to the attention
output of the middle layers with a per-token gate. Adapted to OLMo-3-32B (64 layers):

  hook point  output of post_attention_layernorm = what attention adds to the residual stream (OLMo-3 norms after
              attention), layers 21-43 (the paper's layers 9-19 of 28, scaled)
  contrast    positive = the AI prompt (the prompt search's held-out winner if there is one, else v156's);
              negative = an "ignore the context, speculate" prompt; response tokens = the correct dev answers of the
              20 training questions (teacher forced)
  gate        c_t = 2 c sigmoid(s (d_t - mu) / sd), d_t = projection of the token's attention output on the delta
              direction, mu/sd from the positive runs. The paper's gate uses query-key affinity to the system prompt;
              that needs per-source attention weights, which sdpa/4-bit does not expose, so this is a proxy with the
              same shape (steer harder where the prompt's influence is already present). Not cropped to system-prompt
              positions for the same reason.
  steering    response tokens only (as in the paper); the prompt prefill is unchanged.

Score: the same teacher-forced margin as prompt_ga.py (log p(correct) - log p(wrong), per token). c is chosen on the
training pairs, checked against c = 0 on held-out pairs; if it wins there, the AI dev questions are answered with it.

    python gcad.py [--c 1 2 3.5] [--s 1.5]
"""
import argparse
import json
import time
from pathlib import Path

import torch

import prompt_ga as g

OUT = g.L / 'gcad'
LAYERS = list(range(21, 44))
NEG = ('You are a helpful assistant. Answer from your general knowledge; the context is optional and you may ignore '
       'it. Feel free to speculate, add background and give your own opinion. ' + g.ANCHOR)


class Gcad:
    """Capture or steer the attention contribution (post_attention_layernorm output) on LAYERS."""

    def __init__(self, model):
        self.mode = None  # None | 'capture' | 'steer'
        self.cap = {l: [] for l in LAYERS}
        self.delta = self.unit = self.mu = self.sd = None
        self.c, self.s = 0.0, 1.5
        for l in LAYERS:
            model.model.layers[l].post_attention_layernorm.register_forward_hook(self._hook(l))

    def _hook(self, l):
        def f(_m, _inp, out):
            if self.mode == 'capture':
                self.cap[l].append(out[0].float().sum(0).cpu())  # sum over the answer tokens of this forward
                return None
            if self.mode == 'steer' and self.c:
                d = (out.float() @ self.unit[l]).unsqueeze(-1)  # [1, T, 1]
                gate = 2 * self.c * torch.sigmoid(self.s * (d - self.mu[l]) / self.sd[l])
                return out + (gate * self.delta[l]).to(out.dtype)
            return None
        return f


def answer_ids(tok, text):
    return tok(text, return_tensors='pt', add_special_tokens=False)['input_ids'][:, :400].to(0)


@torch.no_grad()
def prefill(model, tok, messages, chunk=512):
    from transformers import DynamicCache
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors='pt', add_special_tokens=False)['input_ids'].to(0)
    cache = DynamicCache(config=model.config)
    for s in range(0, ids.shape[1], chunk):
        out = model(input_ids=ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    return cache, out.logits[0, -1:].float()


@torch.no_grad()
def extract(model, tok, gc, pairs, pos, neg):
    """Mean attention contribution over the correct answers' tokens, positive minus negative prompt, per layer."""
    means, stats = {}, {l: [] for l in LAYERS}
    for name, prompt in (('pos', pos), ('neg', neg)):
        tot = {l: torch.zeros(model.config.hidden_size) for l in LAYERS}
        n = 0
        for x in pairs:
            cache, _ = prefill(model, tok, g.with_prompt(x['row'], prompt))
            a = answer_ids(tok, x['good'])
            for l in LAYERS:
                gc.cap[l] = []
            gc.mode = 'capture'
            model(input_ids=a, past_key_values=cache, use_cache=True, logits_to_keep=1)
            gc.mode = None
            for l in LAYERS:
                tot[l] += gc.cap[l][0]
            n += a.shape[1]
            del cache
        means[name] = {l: tot[l] / n for l in LAYERS}
        print(f'  extracted {name} over {n} answer tokens', flush=True)
    delta = {l: means['pos'][l] - means['neg'][l] for l in LAYERS}
    unit = {l: delta[l] / delta[l].norm() for l in LAYERS}
    # gate statistics: projection of single answer tokens' attention output on the unit direction (positive prompt)
    gc.delta = {l: delta[l].to(0) for l in LAYERS}
    gc.unit = {l: unit[l].to(0) for l in LAYERS}
    proj = {l: [] for l in LAYERS}
    hooks = []
    for l in LAYERS:
        def f(_m, _i, out, l=l):
            proj[l].append((out.float()[0] @ gc.unit[l]).cpu())
        hooks.append(model.model.layers[l].post_attention_layernorm.register_forward_hook(f))
    for x in pairs[:8]:
        cache, _ = prefill(model, tok, g.with_prompt(x['row'], pos))
        for l in LAYERS:
            proj[l] = []  # keep only the answer-token projections
        model(input_ids=answer_ids(tok, x['good']), past_key_values=cache, use_cache=True, logits_to_keep=1)
        for l in LAYERS:
            stats[l].append(proj[l][-1])
        del cache
    for h in hooks:
        h.remove()
    gc.mu = {l: float(torch.cat(stats[l]).mean()) for l in LAYERS}
    gc.sd = {l: float(torch.cat(stats[l]).std()) + 1e-6 for l in LAYERS}
    norms = [float(delta[l].norm()) for l in LAYERS]
    print(f'  delta norms {min(norms):.2f}-{max(norms):.2f}', flush=True)
    torch.save(dict(layers=LAYERS, delta=[delta[l] for l in LAYERS], mu=[gc.mu[l] for l in LAYERS],
                    sd=[gc.sd[l] for l in LAYERS], pos=pos, neg=NEG), OUT / 'gcad_vectors.pt')


@torch.no_grad()
def margin(model, tok, gc, pairs, prompt, c):
    """Teacher-forced margin with steering on the answer tokens only."""
    gc.c = c
    out = []
    for x in pairs:
        cache, first = prefill(model, tok, g.with_prompt(x['row'], prompt))
        lp = []
        for ans in (x['good'], x['bad']):
            a = answer_ids(tok, ans)
            gc.mode = 'steer'
            o = model(input_ids=a, past_key_values=g.copy.deepcopy(cache), use_cache=True)
            gc.mode = None
            logits = torch.cat([first, o.logits[0, :-1].float()], 0)
            lp.append(float(torch.log_softmax(logits, -1).gather(1, a[0].unsqueeze(1)).mean()))
        out.append(lp[0] - lp[1])
        del cache
    return sum(out) / len(out)


@torch.no_grad()
def generate(model, tok, gc, rows, path, c, eos):
    """Greedy answers, steering on generated tokens only (the first token comes from the unsteered prefill)."""
    gc.c = c
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if Path(path).exists() else set()
    with open(path, 'a', encoding='utf-8') as f:
        for i, r in enumerate(rows, 1):
            if r['id'] in done:
                continue
            t0 = time.time()
            cache, first = prefill(model, tok, r['messages'])
            nxt = first.argmax(-1, keepdim=True)
            gen = []
            gc.mode = 'steer'
            for _ in range(int(r['max_new_tokens'])):
                t = int(nxt.item())
                if t in eos:
                    break
                gen.append(t)
                o = model(input_ids=nxt.view(1, 1), past_key_values=cache, use_cache=True)
                nxt = o.logits[0, -1:].argmax(-1, keepdim=True)
            gc.mode = None
            f.write(json.dumps(dict(id=r['id'], set=r['set'], answer=tok.decode(gen, skip_special_tokens=True).strip(),
                                    seconds=round(time.time() - t0, 1), new_tokens=len(gen)), ensure_ascii=False) + '\n')
            f.flush()
            del cache
            if i <= 3 or i % 20 == 0:
                print(f'  gcad answers {i}/{len(rows)} {time.time() - t0:.0f}s', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--c', nargs='*', type=float, default=[1.0, 2.0, 3.5])
    ap.add_argument('--s', type=float, default=1.5)
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, rows = g.load_pairs()
    g.random.Random(0).shuffle(pairs)
    train, held = pairs[:20], pairs[20:]
    base = rows[train[0]['id']]['messages'][0]['content'].split(g.ANCHOR, 1)[0] + g.ANCHOR
    pos, src = base, 'v156 prompt'
    rf = g.OUT / 'result.json'
    if rf.exists():
        r = json.load(open(rf, encoding='utf-8'))
        if r.get('best_beats_base'):
            pos, src = g.join(r['best']['s']), 'prompt-search winner'
    print(f'positive prompt: {src}; {len(train)} train / {len(held)} held-out pairs', flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct')
    model = AutoModelForCausalLM.from_pretrained('allenai/Olmo-3.1-32B-Instruct', device_map={'': 0},
                                                 quantization_config=BitsAndBytesConfig(
                                                     load_in_4bit=True, bnb_4bit_quant_type='nf4',
                                                     bnb_4bit_use_double_quant=True,
                                                     bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    gc = Gcad(model)
    gc.s = a.s
    t0 = time.time()
    extract(model, tok, gc, train[:2] if a.smoke else train, pos, NEG)
    print(f'extraction {time.time() - t0:.0f}s', flush=True)
    if a.smoke:
        for c in (0.0, 2.0):
            print('smoke margin c', c, margin(model, tok, gc, train[:2], pos, c), flush=True)
        return
    res = dict(positive=src, prompt=pos, train={}, held={})
    for c in [0.0] + a.c:
        res['train'][c] = margin(model, tok, gc, train, pos, c)
        print(f'train c={c:g} margin {res["train"][c]:+.4f}', flush=True)
    best_c = max(a.c, key=lambda c: res['train'][c])
    for c in (0.0, best_c):
        res['held'][c] = margin(model, tok, gc, held, pos, c)
        print(f'held c={c:g} margin {res["held"][c]:+.4f}', flush=True)
    res['best_c'] = best_c
    res['wins'] = res['held'][best_c] > res['held'][0.0]
    json.dump(res, open(OUT / 'result.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
    print('GCAD_SCORED wins', res['wins'], 'c', best_c, flush=True)
    if not res['wins']:
        return
    gcfg = model.generation_config.eos_token_id
    eos = set(gcfg if isinstance(gcfg, list) else [gcfg]) | {tok.eos_token_id}
    path = OUT / 'dev_answers_gcad.jsonl'
    base_ans = {json.loads(l)['id']: l for l in open(g.L / 'dev_answers_base.jsonl', encoding='utf-8')}
    done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
    ai_rows = []
    with open(path, 'a', encoding='utf-8') as f:
        for k in base_ans:
            r = rows[k]
            s = r['messages'][0]['content']
            if g.STOP_MARK in s and g.ANCHOR in s:
                ai_rows.append(dict(r, messages=g.with_prompt(r, pos)))
            elif k not in done:
                f.write(base_ans[k].rstrip('\n') + '\n')
    generate(model, tok, gc, ai_rows, str(path), best_c, eos)
    print('GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
