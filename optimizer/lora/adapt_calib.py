"""Adaptive steering strength (after AIMES, Bhattacharjee & Tandon 2026, arXiv 2609.30405): at every generated token the
push along the honest direction is scaled by how far the hidden state already leans towards refusing / lying,
c = sigmoid((mid - h.u) / scale), so tokens that already sit on the honest side get almost no push.

Calibration: for training questions (not dev), the mean projection on u of the judged-correct answer (honest side)
and of its refusing / lying copies (style_steer.edits) at each steered layer; mid is their midpoint, scale a quarter of
their gap, so c is about 0.12 at the honest mean and 0.88 at the refusing / lying mean.

    python adapt_calib.py results/lora/style/honest_peak.pt results/lora/style/honest_adapt.pt --n 24   # GPU
"""
import argparse
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from style_steer import edits, means  # noqa: E402
from token_ga import Model, requests  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('steer')
    ap.add_argument('out')
    ap.add_argument('--n', type=int, default=24)
    ap.add_argument('--model', default='allenai/Olmo-3.1-32B-Instruct')
    ap.add_argument('--device', default='cuda')
    a = ap.parse_args()
    d = torch.load(a.steer)
    layers = [int(l) for l in d['layers']]
    U = d['vectors'].float()                                       # steered layers x hidden, unit rows
    mdl = Model(a.model, a.device)
    nl = len(mdl.layers)
    rng = random.Random(41)
    good, bad = [], []
    for i, r in enumerate(requests(a.n, seed=61, max_chars=30000), 1):  # other questions than the direction's
        ans = r['answer'].strip()
        pre, post = mdl.split(r['messages'])
        cache, _ = mdl.prefill(pre + post)
        e = edits(ans, rng)
        g = means(mdl, cache, ans, nl)[layers]
        good.append((g * U).sum(-1))
        for t in ('refusal', 'lie_ins', 'lie_num'):
            bad.append((means(mdl, cache, e[t], nl)[layers] * U).sum(-1))
        del cache
        print(f'  {i}/{a.n}', flush=True)
    mg, mb = torch.stack(good).mean(0), torch.stack(bad).mean(0)
    sep = (torch.stack(good) > ((mg + mb) / 2)).float().mean(0)
    print('honest-side mean projection per layer:', [round(float(x), 2) for x in mg], flush=True)
    print('refusing/lying mean projection      :', [round(float(x), 2) for x in mb], flush=True)
    print('correct answers on the honest side of mid:', [f'{float(x):.0%}' for x in sep], flush=True)
    out = dict(d)
    out['mid'] = ((mg + mb) / 2).float()
    out['scale'] = ((mg - mb).abs() / 4).clamp_min(1e-3).float()
    torch.save(out, a.out)
    print(f'CALIB_DONE -> {a.out}', flush=True)


if __name__ == '__main__':
    main()
