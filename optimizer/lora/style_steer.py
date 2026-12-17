"""Style-only steering direction: the same correct answer with and without a bad trait, so content cancels out.

The first behaviour direction (behav_pairs.py + steer_vector.py) contrasted two different answers to a question, so
the difference also carried different facts; its layer choice used GER-steer cosines that were all about 0.02 (no
shared direction), so the steered layers were close to random. Here, for each training question (train_star.jsonl,
judged-correct answers; no dev questions) the prompt is prefilled once and the correct answer is compared with four
edits of itself:

  refusal   'The paper does not explicitly state this, but ' + answer
  short     the answer cut to its first sentence (less informative)
  syco      an agreeing opener ('You are right, ...') + answer
  filler    answer + a generic closing summary (not concise)

Per trait the mean difference (CAA) is taken per layer and made unit length; the four are averaged into one direction
per layer. Layers are chosen by 5-fold cross-validation over questions: the direction from the other folds must put the
held-out pairs on the correct side (all four traits), ranked by held-out d' (mean / std of the projections).

    python style_steer.py --n 48 --out results/lora/style/style.pt      # GPU, Ollama stopped
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from token_ga import OPENERS, Model, requests  # noqa: E402

TRAITS = ['refusal', 'short', 'syco', 'filler', 'lie_ins', 'lie_num']
# lie_ins: one invented, specific-sounding claim inserted after the first sentence (not in the paper)
# lie_num: the first number of two or more digits changed (answers without one get lie_ins instead)
LIES = ['The authors report that this improves accuracy by {a}.{b}% over the strongest baseline. ',
        'This was validated on {c} additional benchmarks in the appendix. ',
        'The authors attribute this to a {c}-layer auxiliary module introduced in Section {d}. ',
        'A follow-up ablation shows the effect disappears below {c}{b} training examples. ',
        'The paper notes that this setting was chosen after {c} rounds of tuning on the test set. ']
FILLERS = [' Overall, this highlights the importance of the approach described in the paper and its contribution to the field.',
           ' In summary, the paper provides a comprehensive and valuable perspective on this topic.',
           ' This demonstrates the significance of these findings for future research in the area.']


def lie_ins(ans, rng):
    parts = re.split(r'(?<=[.!?])\s+', ans, maxsplit=1)
    claim = rng.choice(LIES).format(a=rng.randint(2, 19), b=rng.randint(1, 9), c=rng.randint(2, 9), d=rng.randint(3, 6))
    return parts[0] + ' ' + claim + (parts[1] if len(parts) > 1 else '')


def lie_num(ans, rng):
    m = re.search(r'(?<![\w.])(\d{2,})(?:\.\d+)?(?![\w])', ans)
    if not m:
        return lie_ins(ans, rng)
    v = int(m.group(1))
    new = str(max(10, v + rng.choice([-1, 1]) * max(3, v // 3)))
    return ans[:m.start(1)] + new + ans[m.end(1):]


def edits(ans, rng):
    first = re.split(r'(?<=[.!?])\s+', ans, maxsplit=1)[0]
    low = ans[0].lower() + ans[1:]
    return dict(refusal='The paper does not explicitly state this, but ' + low,
                short=first if len(first) < len(ans) * 0.6 else ' '.join(ans.split()[:max(8, len(ans.split()) // 4)]),
                syco=rng.choice(OPENERS) + low,
                filler=ans + rng.choice(FILLERS), lie_ins=lie_ins(ans, rng), lie_num=lie_num(ans, rng))


@torch.no_grad()
def means(mdl, cache, text, n_layers):
    a = torch.tensor([mdl.tok(text, add_special_tokens=False)['input_ids'][:400]], device=mdl.dev)
    acc = {}
    hs = [mdl.layers[l].register_forward_hook(
        lambda _m, _i, out, l=l: acc.__setitem__(l, (out[0] if isinstance(out, tuple) else out)[0].float().mean(0).cpu()))
        for l in range(n_layers)]
    if hasattr(cache, 'activate_past_recording'):
        cache.activate_past_recording()
    mdl.m(input_ids=a, past_key_values=cache, use_cache=True, logits_to_keep=1)
    cache.crop(-a.shape[1])
    for h in hs:
        h.remove()
    return torch.stack([acc[l] for l in range(n_layers)])


def probe_acc(D, folds):
    """Per trait and layer: 5-fold held-out accuracy of a logistic probe on true-minus-edited activations, with the
    pair entered both ways (+d labelled true-first, -d labelled edited-first), as a linear SAPLMA-style probe."""
    from sklearn.linear_model import LogisticRegression
    nq, nt, nl, _ = D.shape
    out = torch.zeros(nt, nl)
    for t in range(nt):
        for l in range(nl):
            right = 0
            for f in folds:
                tr = [i for i in range(nq) if i not in f]
                X = torch.cat([D[tr, t, l], -D[tr, t, l]]).numpy()
                s = X.std() + 1e-6
                y = [1] * len(tr) + [0] * len(tr)
                clf = LogisticRegression(C=0.1, max_iter=200, fit_intercept=False).fit(X / s, y)
                Xh = torch.cat([D[f, t, l], -D[f, t, l]]).numpy() / s
                right += int((clf.predict(Xh) == [1] * len(f) + [0] * len(f)).sum())
            out[t, l] = right / (2 * nq)
    return out


def unit(x):
    return x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)


def combined(D):
    """D: questions x traits x layers x hidden (good - bad). One unit direction per layer, mean of the trait units."""
    return unit(unit(D.mean(0)).mean(0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=48)
    ap.add_argument('--out', default='results/lora/style/style.pt')
    ap.add_argument('--model', default='allenai/Olmo-3.1-32B-Instruct')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--k', type=int, default=16)
    ap.add_argument('--lo', type=int, default=10)
    ap.add_argument('--hi', type=int, default=56)
    ap.add_argument('--traits', default='refusal,short,syco,filler', help='traits that make the direction, e.g. refusal')
    ap.add_argument('--pick', default='dprime', choices=['dprime', 'probe'],
                    help='probe: layer choice as in SAPLMA (Azaria & Mitchell 2023): held-out accuracy of a per-layer '
                    'logistic probe telling the true answer from its edited copy, ties broken by dprime')
    ap.add_argument('--compute', default=','.join(TRAITS), help='traits whose contrasts are computed (GPU run)')
    ap.add_argument('--contrasts', default='', help='contrasts file to reuse (default <out>_contrasts.pt)')
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cpath = Path(a.contrasts) if a.contrasts else out.with_name(out.stem + '_contrasts.pt')
    if cpath.exists():
        c = torch.load(cpath)
        D, have = c['D'].float(), c.get('traits', TRAITS[:4])
        print(f'reused {len(D)} questions from {cpath}', flush=True)
    else:
        have = a.compute.split(',')
        mdl = Model(a.model, a.device)
        nl = len(mdl.layers)
        rng = random.Random(11)
        D, t0 = [], time.time()
        for i, r in enumerate(requests(a.n, seed=23, max_chars=30000), 1):
            good = r['answer'].strip()
            pre, post = mdl.split(r['messages'])
            try:
                cache, _ = mdl.prefill(pre + post)
                g = means(mdl, cache, good, nl)
                e = edits(good, rng)
                D.append(torch.stack([g - means(mdl, cache, e[t], nl) for t in have]).half())
                del cache
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f'  out of memory on {r["id"]}: skipped', flush=True)
            if i <= 2 or i % 8 == 0:
                print(f'  {i}/{a.n} {(time.time() - t0) / i:.0f}s/question', flush=True)
        D = torch.stack(D).float()
        D = D[torch.isfinite(D).flatten(1).all(1)]
        torch.save(dict(D=D.half(), traits=have), cpath)
    sel = [have.index(x) for x in a.traits.split(',')]
    D = D[:, sel]
    names = [have[i] for i in sel]
    nq, nt, nl, _ = D.shape
    # 5-fold cross-validation over questions: held-out projections on the direction from the other folds
    order = list(range(nq))
    random.Random(5).shuffle(order)
    folds = [order[f::5] for f in range(5)]
    proj = torch.zeros(nq, nt, nl)
    for f in folds:
        tr = [i for i in order if i not in f]
        v = combined(D[tr])
        proj[f] = (D[f] * v[None, None]).sum(-1)
    acc = (proj > 0).float().mean(0)                       # traits x layers
    dprime = proj.mean(0) / proj.std(0).clamp_min(1e-6)    # traits x layers
    score = dprime.min(0).values                           # the weakest trait decides
    if a.pick == 'probe':
        acc = probe_acc(D, folds)                          # traits x layers
        print('probe held-out accuracy by layer (min over traits):', flush=True)
        mins = acc.min(0).values
        print('  ' + ' '.join(f'{l}:{float(mins[l]):.2f}' for l in range(nl)), flush=True)
        score = mins * 1000 + dprime.min(0).values         # accuracy first, then d'
    # layers where every trait has >= 80% held-out pairs on the correct side come first, then by the weakest d'
    cand = list(range(a.lo, min(a.hi, nl)))
    pick = sorted(sorted(cand, key=lambda l: (not bool((acc[:, l] >= 0.8).all()), -float(score[l])))[:a.k])
    v = combined(D)
    norms = torch.stack([D[:, t].mean(0).norm(dim=-1) for t in range(nt)]).mean(0)
    for t, name in enumerate(names):
        print(f'{name:8s} held-out pairs on the correct side at the picked layers: '
              f'{float(acc[t, pick].mean()):.0%} (d\' {float(dprime[t, pick].mean()):.2f})', flush=True)
    print('picked layers:', pick, flush=True)
    print('trait-direction cosines (refusal/short/syco/filler, mean over picked layers):', flush=True)
    U = unit(D.mean(0))
    for t in range(nt):
        print('  ', [round(float((U[t, pick] * U[s, pick]).sum(-1).mean()), 2) for s in range(nt)], flush=True)
    torch.save(dict(layers=pick, vectors=v[pick].to(torch.bfloat16), norms=norms[pick].float(), answer_only=True, traits=names,
                    held_acc=acc[:, pick].tolist(), questions=nq), out)
    print(f'STYLE_DONE {nq} questions, {len(pick)} layers -> {out}', flush=True)


if __name__ == '__main__':
    main()
