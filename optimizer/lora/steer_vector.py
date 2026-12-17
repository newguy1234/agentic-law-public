"""Steering directions for the reader from the STaR pairs (activation steering, no training).

For each training question the base model answered wrongly and STaR fixed, the same prompt (no hint) is followed
once by the wrong base answer and once by the judged-correct rewrite. The mean residual-stream activation over the
answer tokens is recorded at every decoder layer. The direction is built as in GER-steer (Jiang et al. 2026,
arXiv 2603.12298): per-layer contrastive means (CAA, Rimsky et al. 2024) are corrected towards the one direction
shared across layers (top singular vector of the normalised layer-to-layer changes of the contrast), and only the
layers that agree best with it are steered.

Run with Ollama stopped (see gpu-fault memory note). Writes a .pt file used by gen_dev.py --steer and the package.

    python steer_vector.py results/lora/train_star.jsonl results/lora/self/dev_answers_base.jsonl results/lora/steer_star.pt
"""
import argparse
import json
import random
import time

import torch

MODEL = 'allenai/Olmo-3.1-32B-Instruct'


@torch.no_grad()
def answer_means(model, layers, prompt_ids, answer_ids, chunk=512):
    """Mean output of every decoder layer over the answer tokens (prompt fed in chunks, as in gen_dev.greedy)."""
    from transformers import DynamicCache
    cache = DynamicCache(config=model.config)
    for s in range(0, prompt_ids.shape[1], chunk):
        model(input_ids=prompt_ids[:, s:s + chunk], past_key_values=cache, use_cache=True, logits_to_keep=1)
    got = [None] * len(layers)

    def hook(i):
        def f(_m, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            got[i] = h[0].float().mean(0).cpu()
        return f
    handles = [layer.register_forward_hook(hook(i)) for i, layer in enumerate(layers)]
    try:
        model(input_ids=answer_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    finally:
        for h in handles:
            h.remove()
    return torch.stack(got)  # layers x hidden


def direction(D, k, gamma, lo, hi):
    """D: pairs x layers x hidden contrasts (correct - wrong). Returns layer ids, unit vectors and CAA norms."""
    caa = D.mean(0)                                   # per-layer mean difference (CAA)
    norms = caa.norm(dim=-1)
    raw = caa / norms[:, None]
    g = D[:, 1:] - D[:, :-1]                          # layer-to-layer change of the contrast ("velocity")
    g = g / g.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    u = torch.linalg.svd(g.reshape(-1, g.shape[-1]), full_matrices=False).Vh[0]
    if (raw @ u).sum() < 0:
        u = -u
    cos = raw @ u
    cand = [l for l in range(lo, hi) if l < D.shape[1]]
    pick = sorted(sorted(cand, key=lambda l: -float(cos[l].abs()))[:k])
    vec = raw + gamma * cos.abs()[:, None] * u[None]
    vec = vec / vec.norm(dim=-1, keepdim=True)
    return pick, vec, norms, cos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('star')
    ap.add_argument('base_answers')
    ap.add_argument('out')
    ap.add_argument('--model', default=MODEL)
    ap.add_argument('--layers-k', type=int, default=16)
    ap.add_argument('--gamma', type=float, default=3.0)
    ap.add_argument('--lo', type=int, default=10, help='first layer that may be steered')
    ap.add_argument('--hi', type=int, default=56, help='steered layers stay below this one')
    ap.add_argument('--max-prompt-tokens', type=int, default=11000)
    ap.add_argument('--reuse', default='', help='contrasts file from an earlier run (<out>_contrasts.pt): only --extra pairs are computed')
    ap.add_argument('--no-star', action='store_true', help='leave out the STaR pairs (direction from --extra only)')
    ap.add_argument('--extra', default='', help='more pairs (dev_flip_pairs.py: messages, good, bad, set)')
    ap.add_argument('--fold', nargs='*', default=[],
                    help='also write <out>_no_<sets>.pt built without the --extra pairs of these sets, e.g. scidqa60 samples25,spiqaB60')
    a = ap.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(a.model)
    base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(a.base_answers, encoding='utf-8')}
    pairs = [dict(r, good=r['answer'], bad=base[r['id']], set='star')
             for r in map(json.loads, open(a.star, encoding='utf-8')) if r.get('star') and base.get(r['id'])]
    print(f'{len(pairs)} STaR pairs', flush=True)
    if a.reuse or a.no_star:
        pairs = []  # the earlier pairs come from the contrasts file, or the direction uses --extra pairs only
    if a.extra:
        extra = [json.loads(l) for l in open(a.extra, encoding='utf-8')]
        pairs += extra
        print(f'{len(extra)} extra pairs from {a.extra}', flush=True)
    D, ids = [], []
    if pairs:
        torch.cuda.set_per_process_memory_fraction(0.9, 0)  # past the cap a pair is skipped, never spilled into system RAM
        model = AutoModelForCausalLM.from_pretrained(a.model, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
        model.eval()
        layers = model.model.layers
        t0 = time.time()
        for n, r in enumerate(pairs, 1):
            prompt = tok.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True)
            p = tok(prompt, return_tensors='pt', add_special_tokens=False).input_ids.to(0)
            if p.shape[1] > a.max_prompt_tokens:
                continue
            good = tok(r['good'].strip(), return_tensors='pt', add_special_tokens=False).input_ids[:, :700].to(0)
            bad = tok(r['bad'].strip(), return_tensors='pt', add_special_tokens=False).input_ids[:, :700].to(0)
            try:
                D.append(answer_means(model, layers, p, good) - answer_means(model, layers, p, bad))
                ids.append((r['id'], r['set']))
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f'  out of memory on {r["id"]} ({p.shape[1]} prompt tokens): skipped', flush=True)
            if n <= 2 or n % 20 == 0:
                print(f'  {n}/{len(pairs)} {(time.time() - t0) / n:.0f}s/pair, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
    D = torch.stack(D) if D else torch.zeros(0, 64, 5120)
    ok = torch.isfinite(D).flatten(1).all(1)
    for i in torch.nonzero(~ok).flatten().tolist():
        print(f'  non-finite contrast for {ids[i][0]}: dropped', flush=True)
    D, ids = D[ok], [x for x, k in zip(ids, ok.tolist()) if k]
    if a.reuse:
        old = torch.load(a.reuse)
        oD, oids = old['D'].float(), [tuple(x) for x in old['ids']]
        ok = torch.isfinite(oD).flatten(1).all(1)
        for i in torch.nonzero(~ok).flatten().tolist():
            print(f'  non-finite reused contrast for {oids[i][0]}: dropped', flush=True)
        oD, oids = oD[ok], [x for x, k in zip(oids, ok.tolist()) if k]
        if not len(D):
            D = D.reshape(0, *oD.shape[1:])
        D, ids = torch.cat([oD, D]), oids + ids
        print(f'{len(oids)} reused pairs + {len(ids) - len(oids)} new = {len(ids)}', flush=True)
    torch.save(dict(D=D.to(torch.float16), ids=ids), a.out.replace('.pt', '_contrasts.pt'))  # rebuild folds without the GPU
    for sets in a.fold:
        keep = [i for i, (_, s) in enumerate(ids) if s not in sets.split(',')]
        pk, v, nm, _ = direction(D[keep], a.layers_k, a.gamma, a.lo, a.hi)
        path = a.out.replace('.pt', f'_no_{sets.replace(",", "_")}.pt')
        torch.save(dict(layers=pk, vectors=v[pk].to(torch.bfloat16), norms=nm[pk].float(), pairs=len(keep), gamma=a.gamma), path)
        print(f'fold without {sets}: {len(keep)} pairs, layers {pk} -> {path}', flush=True)
    pick, vec, norms, cos = direction(D, a.layers_k, a.gamma, a.lo, a.hi)
    # Is the direction real? Build it from half the pairs and check it on the other half.
    order = list(range(len(D)))
    random.Random(5).shuffle(order)
    h1, h2 = D[order[:len(D) // 2]], D[order[len(D) // 2:]]
    _, v1, _, _ = direction(h1, a.layers_k, a.gamma, a.lo, a.hi)
    _, v2, _, _ = direction(h2, a.layers_k, a.gamma, a.lo, a.hi)
    agree = [float(v1[l] @ v2[l]) for l in pick]
    held = [float(((h2[:, l] @ v1[l]) > 0).float().mean()) for l in pick]
    print('steered layers:', pick, flush=True)
    print('cosine with the shared direction:', [round(float(cos[l]), 2) for l in pick], flush=True)
    print(f'split-half agreement of the per-layer directions: mean {sum(agree) / len(agree):.2f} '
          f'(min {min(agree):.2f}); held-out pairs on the correct side: {sum(held) / len(held):.0%}', flush=True)
    torch.save(dict(layers=pick, vectors=vec[pick].to(torch.bfloat16), norms=norms[pick].float(), ids=ids,
                    gamma=a.gamma, split_half=agree, held_out=held), a.out)
    print(f'STEER_DONE {len(ids)} pairs -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
