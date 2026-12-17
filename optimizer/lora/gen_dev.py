"""Answer the exported dev requests with the bf16 model, without and with an adapter (rented GPU with 80 GB).
Greedy decoding, as on the competition server. The answers are judged afterwards on the development machine.

    python gen_dev.py --prompts dev_prompts.jsonl --adapters reader_adapter_epoch1 reader_adapter_epoch2
Writes dev_answers_base.jsonl and dev_answers_<adapter>.jsonl (restartable: finished ids are skipped).
"""
import argparse
import json
import time
from pathlib import Path

import torch

MODEL = 'allenai/Olmo-3.1-32B-Instruct'


def _lookup(seq, k, sizes=(3, 2)):
    """Prompt-lookup candidates: the tokens that followed the latest earlier occurrence of the last n-gram."""
    for n in sizes:
        if len(seq) <= n:
            continue
        tail = seq[-n:]
        for i in range(len(seq) - n - 1, -1, -1):
            if seq[i:i + n] == tail:
                return seq[i + n:i + n + k]
    return []


@torch.no_grad()
def greedy(model, ids, max_new, eos, chunk=512, lookup=10, free=None, plaus=0.1):
    """Greedy decoding with the prompt fed in chunks: Olmo-3's sliding-window layers make attention build a full
    prompt x prompt matrix in one pass (several GB at 9k tokens), which spills a 24 GB card into shared memory.
    The last prompt chunk is always longer than 32 tokens, so answer-only steering (<= 32 new tokens) never touches
    the prompt. With lookup > 0, prompt-lookup decoding (as the package's generate(prompt_lookup_num_tokens=...)):
    up to `lookup` tokens copied from an earlier match are checked in one pass and the greedy prefix is kept, so
    the output is the greedy answer, produced in fewer forward passes.

    free: the same request without the context (AdaCAD, Wang et al. NAACL 2025, after context-aware decoding, Shi et
    al. NAACL 2024). Both runs see the same answer tokens; at every position the next token is the argmax of
    (1 + a) log p(.|context) - a log p(.|no context), with a = JSD(p(.|context), p(.|no context)), among tokens with
    p(.|context) >= plaus x the top probability. Where the two runs agree a is about 0, so the answer stays greedy."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    n = ids.shape[1]
    starts = list(range(0, n, chunk))
    if len(starts) > 1 and n - starts[-1] <= 32:
        starts.pop()
    for i, s in enumerate(starts):
        e = starts[i + 1] if i + 1 < len(starts) else n
        out = model(input_ids=ids[:, s:e], past_key_values=cache, use_cache=True, logits_to_keep=1)
    fcache = None
    if free is not None:
        fcache = DynamicCache(config=model.config)
        for s in range(0, free.shape[1], chunk):
            fout = model(input_ids=free[:, s:s + chunk], past_key_values=fcache, use_cache=True, logits_to_keep=1)
        pick = lambda lc, lf: _cad(lc, lf, plaus)
    else:
        pick = lambda lc, lf: lc.argmax(-1)
    nxt = int(pick(out.logits[0, -1:].float(), fout.logits[0, -1:].float() if fcache is not None else None)[0])
    seq = ids[0].tolist()
    gen = []
    while True:
        if nxt in eos or len(gen) >= max_new:
            break
        gen.append(nxt)
        seq.append(nxt)
        if len(gen) >= max_new:
            break
        cands = _lookup(seq, min(lookup, max_new - len(gen))) if lookup else []
        for c in (cache, fcache):
            if c is not None and cands and hasattr(c, 'activate_past_recording'):  # sliding-window layers: keep what a rejected token overwrites
                c.activate_past_recording()
        x = torch.tensor([[nxt] + cands], device=ids.device)
        out = model(input_ids=x, past_key_values=cache, use_cache=True)
        lf = model(input_ids=x, past_key_values=fcache, use_cache=True).logits[0].float() if fcache is not None else None
        preds = pick(out.logits[0].float(), lf).tolist()
        acc = 0
        while acc < len(cands) and cands[acc] == preds[acc] and cands[acc] not in eos and len(gen) < max_new:
            gen.append(cands[acc])
            seq.append(cands[acc])
            acc += 1
        if len(cands) - acc:
            cache.crop(-(len(cands) - acc))
            if fcache is not None:
                fcache.crop(-(len(cands) - acc))
        nxt = preds[acc]
    return gen


def _cad(lc, lf, plaus):
    """AdaCAD choice per position: lc, lf = logits with / without the context (positions x vocab)."""
    pc, pf = lc.log_softmax(-1), lf.log_softmax(-1)
    m = 0.5 * (pc.exp() + pf.exp())
    jsd = 0.5 * ((pc.exp() * (pc - m.clamp_min(1e-12).log())).sum(-1) + (pf.exp() * (pf - m.clamp_min(1e-12).log())).sum(-1))
    a = (jsd / torch.log(torch.tensor(2.0))).clamp(0, 1)[:, None]          # in bits, 0..1
    score = (1 + a) * pc - a * pf
    ok = pc >= pc.max(-1, keepdim=True).values + torch.log(torch.tensor(plaus))
    return score.masked_fill(~ok, float('-inf')).argmax(-1)


def free_messages(r):
    """The request without its context: same system prompt, the question alone."""
    return [r['messages'][0], dict(role='user', content='Question: ' + r['question'])]


@torch.no_grad()
def run(model, tok, rows, path, cad=False):
    g = model.generation_config.eos_token_id
    eos = set(g if isinstance(g, list) else [g]) | {tok.eos_token_id}
    done = {json.loads(line)['id'] for line in open(path, encoding='utf-8')} if Path(path).exists() else set()
    with open(path, 'a', encoding='utf-8') as f:
        for i, r in enumerate(rows, 1):
            if r['id'] in done:
                continue
            t0 = time.time()
            prompt = tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True)
            inputs = tok(prompt, return_tensors='pt', add_special_tokens=False).to(model.device)
            free = None
            if cad:
                free = tok(tok.apply_chat_template(free_messages(r), tokenize=False, add_generation_prompt=True),
                           return_tensors='pt', add_special_tokens=False).input_ids.to(model.device)
            gen = greedy(model, inputs['input_ids'], int(r['max_new_tokens']), eos, free=free)
            text = tok.decode(gen, skip_special_tokens=True).strip()
            f.write(json.dumps(dict(id=r['id'], set=r['set'], answer=text, seconds=round(time.time() - t0, 1),
                                    new_tokens=len(gen)), ensure_ascii=False) + '\n')
            f.flush()
            if i <= 3 or i % 20 == 0:
                print(f'  {path}: {i}/{len(rows)} {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)


class Steer:
    """Add strength x (per-layer CAA norm) x unit direction to the output of the chosen decoder layers
    (steer_vector.py), at every position, prompt included. answer_only: generated tokens only. mid/scale
    (adapt_calib.py): push scaled per token by sigmoid((mid - h.u) / scale). regions (gold_steer.py): one direction
    per topic region; the region whose centroid is nearest (cosine) to the last prompt position's state at the
    region layer is used for the whole answer."""

    def __init__(self, model, path, strength):
        d = torch.load(path)
        self.handles = []
        dev = next(model.parameters()).device
        layers = model.model.layers if hasattr(model, 'model') and hasattr(model.model, 'layers') else model.base_model.model.model.layers
        only = bool(d.get('answer_only'))
        adapt = 'mid' in d
        reg = d.get('regions')
        V, N = d['vectors'].float(), d['norms'].float()
        MID, SC = (d['mid'].float(), d['scale'].float()) if adapt else (None, None)
        if reg is None:  # one region
            V, N = V[None], N[None]
            MID, SC = (MID[None], SC[None]) if adapt else (None, None)
        self.region = [0]
        if reg is not None:
            C = reg['centroids'].float().to(dev)
            C = C / C.norm(dim=-1, keepdim=True)

            def pick(_m, _inp, out, C=C):
                h = out[0] if isinstance(out, tuple) else out
                if h.shape[1] > 32:  # a prompt chunk; the last one decides
                    x = h[0, -1].float()
                    self.region[0] = int((C @ (x / x.norm())).argmax())
                return None
            self.handles.append(layers[int(reg['layer'])].register_forward_hook(pick))
        for i, l in enumerate(d['layers']):
            add = (strength * N[:, i, None] * V[:, i]).to(torch.bfloat16).to(dev)      # regions x hidden
            ad = (V[:, i].to(dev), MID[:, i].to(dev), SC[:, i].to(dev)) if adapt else None
            self.handles.append(layers[l].register_forward_hook(self._hook(add, only, ad, self.region)))

    @staticmethod
    def _hook(add, only=False, ad=None, region=(0,)):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            if only and h.shape[1] > 32:  # prompt-lookup steps feed <= 11
                return out
            k = region[0]
            a = add[k].to(h.dtype)
            if ad is not None:
                u, mid, scale = ad
                c = torch.sigmoid((mid[k] - h.float() @ u[k]) / scale[k])          # batch x positions
                a = (c[..., None] * add[k].float()).to(h.dtype)
            if isinstance(out, tuple):
                return (h + a,) + tuple(out[1:])
            return h + a
        return f

    def remove(self):
        for h in self.handles:
            h.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompts', default='dev_prompts.jsonl')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--adapters', nargs='*', default=[])
    ap.add_argument('--skip-base', action='store_true')
    ap.add_argument('--four-bit', action='store_true', help='load the base model in 4-bit (24 GB GPU)')
    ap.add_argument('--sets', nargs='*', default=[], help='only these dev sets, e.g. scidqa60 spiqaB60 samples25')
    ap.add_argument('--out-dir', default='.')
    ap.add_argument('--steer', nargs='*', default=[],
                    help='steering files from steer_vector.py, each as FILE or FILE@set1,set2 (used for those sets only)')
    ap.add_argument('--tag', default='steer', help='steered answers go to dev_answers_<tag>_m<strength>.jsonl')
    ap.add_argument('--ai-only', default='', help='contexts folder with domain labels: steer AI questions only, copy the '
                    'base answer for the others (as the package does)')
    ap.add_argument('--only-ids', default='', help='JSON list of ids to steer (gate_probe.py gate_fired_dev.json); the '
                    'other AI rows copy the base answer, as the gated package would produce')
    ap.add_argument('--cad', action='store_true', help='AdaCAD answers for the AI rows -> dev_answers_<tag>.jsonl (needs --ai-only)')
    ap.add_argument('--strengths', nargs='*', type=float, default=[], help='steering strengths, one dev run each')
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    rows = [json.loads(line) for line in open(a.prompts, encoding='utf-8')]
    if a.four_bit:  # 24 GB GPU: same quantisation as training; compare base and adapter under equal conditions
        from transformers import BitsAndBytesConfig
        model = AutoModelForCausalLM.from_pretrained(a.model, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    else:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16, device_map='cuda')
    if a.sets:
        rows = [r for r in rows if r['set'] in a.sets]
    model.eval()
    if not a.skip_base:
        run(model, tok, rows, str(Path(a.out_dir) / 'dev_answers_base.jsonl'))
    ai = None
    if a.ai_only:
        ai = {it['id'] for f in Path(a.ai_only).glob('contexts_*.json')
              for it in json.loads(f.read_text(encoding='utf-8')) if it.get('domain', 'AI') == 'AI'}
    only = set(json.load(open(a.only_ids, encoding='utf-8'))) if a.only_ids else None
    for m in a.strengths:
        path = Path(a.out_dir) / f'dev_answers_{a.tag}_m{m:g}.jsonl'
        if ai is not None:  # not steered in the package: same answer as the base model
            base = {json.loads(l)['id']: l for l in open(Path(a.out_dir) / 'dev_answers_base.jsonl', encoding='utf-8')}
            done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
            with open(path, 'a', encoding='utf-8') as f:
                for r in rows:
                    if (r['id'] not in ai or (only is not None and r['id'] not in only)) and r['id'] not in done and r['id'] in base:
                        f.write(base[r['id']].rstrip('\n') + '\n')
        for spec in a.steer:
            file, _, sets = spec.partition('@')
            part = [r for r in rows if (not sets or r['set'] in sets.split(',')) and (ai is None or r['id'] in ai)
                    and (only is None or r['id'] in only)]
            st = Steer(model, file, m)
            run(model, tok, part, str(path))
            st.remove()
    if a.cad:
        path = Path(a.out_dir) / f'dev_answers_{a.tag}.jsonl'
        base = {json.loads(l)['id']: l for l in open(Path(a.out_dir) / 'dev_answers_base.jsonl', encoding='utf-8')}
        done = {json.loads(l)['id'] for l in open(path, encoding='utf-8')} if path.exists() else set()
        with open(path, 'a', encoding='utf-8') as f:
            for r in rows:
                if r['id'] not in ai and r['id'] not in done and r['id'] in base:
                    f.write(base[r['id']].rstrip(chr(10)) + chr(10))
        run(model, tok, [r for r in rows if r['id'] in ai], str(path), cad=True)
    for name in a.adapters:
        from peft import PeftModel
        tuned = PeftModel.from_pretrained(model, name)  # not merged here, so the next adapter starts from clean weights
        tuned.eval()
        run(tuned, tok, rows, str(Path(a.out_dir) / f'dev_answers_{Path(name).name}.jsonl'))
        model = tuned.unload()
    print('GEN_DONE', flush=True)


if __name__ == '__main__':
    main()
