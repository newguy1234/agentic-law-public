"""Steering towards expert reference answers (no model answer is treated as gold).

For QASA training questions (expert-written reference answers, grounded in the paper) the prompt is prefilled once and
the mean decoder-layer output over the reference tokens is compared with the mean over the base model's own answer to
the same prompt (results/lora/self/dev_answers_base.jsonl). The per-layer difference (reference - model) points from how
the model answers towards how an expert answers. Layers are chosen by 5-fold held-out d' over questions (style_steer.py);
the push is loose: adaptive per token (adapt_calib-style midpoint between the two projections) at a low strength.

Regions: the questions span very different topics, so the last-prompt-position state at --region-layer is clustered
(k-means, --regions) and each region gets its own direction, shrunk towards the shared one (weight n / (n + 40)).
At answer time the request's prompt state picks the nearest region centroid (cosine).

Length: expert references are short (QASA median 29 words, Accel-IR 11), so the model answer is cut to the reference's
token count before averaging; the direction then reflects how an expert answers, not how much.

Physics (--domain physics): Accel-IR expert_core (Dai 2025, PSI; expert questions, answers and the source chunk) as
facility-style requests (the DONES system prompt, the chunk as context). --build-accel writes the requests for
gen_dev.py (base answers in results/lora/accel/dev_answers_base.jsonl); the direction goes to gold_physics.pt.

    python gold_steer.py --n 160                    # AI (QASA): GPU, Ollama stopped -> style/gold.pt
    python gold_steer.py --build-accel              # CPU -> results/lora/accel/prompts.jsonl
    python gold_steer.py --domain physics --n 200 --regions 1   # GPU -> style/gold_physics.pt
    python gold_steer.py --domain figure --n 150 --regions 1    # GPU -> style/gold_figure.pt (figure_requests.py first)
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_steer import means  # noqa: E402
from token_ga import Model  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / 'results/lora'
S = L / 'style'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=160)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--lo', type=int, default=10)
    ap.add_argument('--hi', type=int, default=56)
    ap.add_argument('--regions', type=int, default=4)
    ap.add_argument('--region-layer', type=int, default=20)
    ap.add_argument('--domain', default='ai', choices=['ai', 'physics', 'figure'])
    ap.add_argument('--build-accel', action='store_true')
    a = ap.parse_args()
    if a.build_accel:
        return build_accel()
    tag = {'ai': '', 'physics': '_physics', 'figure': '_figure'}[a.domain]
    cpath = S / f'gold{tag}_contrasts.pt'
    if cpath.exists():
        c = torch.load(cpath)
    else:
        if a.domain == 'ai':
            base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(L / 'self/dev_answers_base.jsonl', encoding='utf-8')}
            rows = [json.loads(l) for l in open(L / 'train_star.jsonl', encoding='utf-8')]
            rows = [r for r in rows if r['source'] == 'qasa' and base.get(r['id']) and len(r['reference'].split()) >= 8
                    and len(r['messages'][1]['content']) <= 30000]
        elif a.domain == 'figure':  # SPIQA test-C figure/table questions (figure_requests.py), base answers by gen_dev.py
            base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(L / 'figure/dev_answers_base.jsonl', encoding='utf-8')}
            rows = [json.loads(l) for l in open(L / 'figure/prompts.jsonl', encoding='utf-8')]
            rows = [r for r in rows if base.get(r['id'])]
        else:
            base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(L / 'accel/dev_answers_base.jsonl', encoding='utf-8')}
            rows = [json.loads(l) for l in open(L / 'accel/prompts.jsonl', encoding='utf-8')]
            rows = [r for r in rows if base.get(r['id']) and len(r['reference'].split()) >= 3]
        random.Random(7).shuffle(rows)
        mdl = Model('allenai/Olmo-3.1-32B-Instruct', 'cuda')
        nl = len(mdl.layers)
        mdl.hook([a.region_layer])                                # last-position state, read right after the prefill
        G, M, P, ids, t0 = [], [], [], [], time.time()
        for i, r in enumerate(rows[:a.n], 1):
            pre, post = mdl.split(r['messages'])
            try:
                cache, _ = mdl.prefill(pre + post)
                p_state = mdl.last[a.region_layer].cpu().half()
                ref = r['reference'].strip()
                n_ref = len(mdl.tok(ref, add_special_tokens=False)['input_ids'])
                own = mdl.tok.decode(mdl.tok(base[r['id']].strip(), add_special_tokens=False)['input_ids'][:max(n_ref, 6)])
                G.append(means(mdl, cache, ref, nl).half())
                M.append(means(mdl, cache, own, nl).half())             # cut to the reference's length
                P.append(p_state)
                ids.append(r['id'])
                del cache
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
            if i <= 2 or i % 20 == 0:
                print(f'  {i}/{a.n} {(time.time() - t0) / i:.0f}s/question', flush=True)
        c = dict(G=torch.stack(G), M=torch.stack(M), P=torch.stack(P), ids=ids, region_layer=a.region_layer)
        torch.save(c, cpath)
    G, M = c['G'].float(), c['M'].float()
    D = G - M                                                     # questions x layers x hidden
    nq, nl, _ = D.shape
    order = list(range(nq))
    random.Random(5).shuffle(order)
    folds = [order[f::5] for f in range(5)]
    proj = torch.zeros(nq, nl)
    for f in folds:
        tr = [i for i in order if i not in f]
        v = D[tr].mean(0)
        v = v / v.norm(dim=-1, keepdim=True)
        proj[f] = (D[f] * v[None]).sum(-1)
    acc = (proj > 0).float().mean(0)
    dp = proj.mean(0) / proj.std(0).clamp_min(1e-6)
    print('held-out d\' by layer:', ' '.join(f'{l}:{float(dp[l]):.2f}' for l in range(nl)), flush=True)
    pick = sorted(sorted(range(a.lo, min(a.hi, nl)), key=lambda l: -float(dp[l]))[:a.k])
    v = D.mean(0)
    norms = v.norm(dim=-1)
    u = v / norms[:, None]
    pg, pm = (G * u[None]).sum(-1).mean(0), (M * u[None]).sum(-1).mean(0)   # projections of expert / model answers
    print(f'picked layers {pick}; held-out pairs on the expert side {float(acc[pick].mean()):.0%} (d\' {float(dp[pick].mean()):.2f})', flush=True)
    out = dict(layers=pick, vectors=u[pick].to(torch.bfloat16), norms=norms[pick].float(), answer_only=True,
               mid=((pg + pm) / 2)[pick].float(), scale=((pg - pm).abs() / 4).clamp_min(1e-3)[pick].float(), questions=nq)
    if a.regions > 1:
        from sklearn.cluster import KMeans
        Pn = c['P'].float()
        Pn = Pn / Pn.norm(dim=-1, keepdim=True)
        km = KMeans(a.regions, n_init=10, random_state=0).fit(Pn.numpy())
        lab = torch.tensor(km.labels_)
        C = torch.tensor(km.cluster_centers_, dtype=torch.float32)
        rows = {json.loads(l)['id']: json.loads(l)['question'] for l in open(L / 'train_star.jsonl', encoding='utf-8')}
        V, N, MID, SC = [], [], [], []
        for k in range(a.regions):
            mem = (lab == k).nonzero().flatten()
            n = len(mem)
            vk = (n * D[mem].mean(0) + 40 * D.mean(0)) / (n + 40)     # shrunk towards the shared direction
            nk = vk.norm(dim=-1)
            uk = vk / nk[:, None]
            gk, mk = (G[mem] * uk[None]).sum(-1).mean(0), (M[mem] * uk[None]).sum(-1).mean(0)
            V.append(uk[pick]); N.append(nk[pick]); MID.append(((gk + mk) / 2)[pick]); SC.append(((gk - mk).abs() / 4).clamp_min(1e-3)[pick])
            cos = float((uk[pick] * u[pick]).sum(-1).mean())
            print(f'region {k}: {n} questions, cosine with the shared direction {cos:.2f}; e.g. '
                  + ' | '.join(rows.get(c['ids'][i], '')[:70] for i in mem[:3].tolist()), flush=True)
        out.update(vectors=torch.stack(V).to(torch.bfloat16), norms=torch.stack(N).float(), mid=torch.stack(MID).float(),
                   scale=torch.stack(SC).float(), regions=dict(layer=int(c.get('region_layer', a.region_layer)), centroids=C))
    torch.save(out, S / f'gold{tag}.pt')
    print(f'GOLD_DONE {nq} questions -> {S / f"gold{tag}.pt"}', flush=True)



def build_accel():
    """Accel-IR expert_core as facility-style requests (system prompt of the DONES dev requests)."""
    import csv
    sys_msg = next(json.loads(l)['messages'][0] for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')
                   if json.loads(l)['set'] == 'dones')
    rows = list(csv.DictReader(open(ROOT / 'data/benchmarks/accel_ir/Accel_IR_expert_core.csv', encoding='utf-8-sig')))
    out = L / 'accel'
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out / 'prompts.jsonl', 'w', encoding='utf-8') as f:
        for i, r in enumerate(rows):
            q, chunk = r['Question'].strip(), r['chunk_text'].strip()
            if not q or not chunk or not r['Answer'].strip():
                continue
            title = r["Referenced_file(s)"].strip().removesuffix(".pdf")
            user = f"Question: {q}\n\nContext:\n[A{i}] {title}\n{chunk}\n\nQuestion (answer this): {q}"
            f.write(json.dumps(dict(id=f'accel_{i}', set='accel', question=q, reference=r['Answer'].strip(),
                                    messages=[sys_msg, dict(role='user', content=user)], max_new_tokens=400),
                               ensure_ascii=False) + '\n')
            n += 1
    print(f'{n} Accel-IR requests -> {out / "prompts.jsonl"}', flush=True)


if __name__ == '__main__':
    main()
