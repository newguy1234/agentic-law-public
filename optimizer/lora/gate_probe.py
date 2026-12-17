"""Probe-gated steering (conditional activation steering, Lee et al. 2024; probe as in SAPLMA, Azaria & Mitchell 2023).

Every steering build so far changed almost every AI answer (0 of 135 identical) to fix a handful, and lost live. Here a
probe reads the reader's hidden state at the last prompt position (before the first answer token) and predicts whether
the unsteered answer will be judged wrong. Steering is switched on only for the requests it flags, so the other answers
stay exactly v156's.

  states   python gate_probe.py states       GPU, Ollama stopped: last-prompt-position states at every layer for the
                                             1,001 training requests (train_star.jsonl) and the AI dev requests
  train    python gate_probe.py train        CPU: per-layer logistic probe, 5-fold AUC on training requests, the best
                                             layer checked on dev (labels: v156's judged dev answers); writes gate.pt
                                             with a threshold that fires on --rate of training requests
Labels: training = base answer judged wrong by the routed judge (style/gate_labels.json); dev = v156 routed verdicts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / 'results/lora'
S = L / 'style'
MODEL = 'allenai/Olmo-3.1-32B-Instruct'


def requests():
    tr = [json.loads(l) for l in open(L / 'train_star.jsonl', encoding='utf-8')]
    dev = [json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')]
    ai = {it['id'] for f in (ROOT / 'results/evaluator_v2_20261014/ctx_v145').glob('contexts_*.json')
          for it in json.loads(f.read_text(encoding='utf-8')) if it.get('domain', 'AI') == 'AI'}
    dev = [r for r in dev if r['set'] in ('samples25', 'spiqaB60', 'scidqa60') and r['id'] in ai]
    # every wrong training answer plus 300 correct ones (prefill is ~12 s per request on the 4-bit model)
    import random
    lab = json.load(open(S / 'gate_labels.json', encoding='utf-8'))
    wrong = [r for r in tr if r['id'] in lab and not lab[r['id']]['correct']]
    right = [r for r in tr if r['id'] in lab and lab[r['id']]['correct']]
    random.Random(3).shuffle(right)
    tr = wrong + right[:300]
    return [('dev', r['id'], r['messages']) for r in dev] + [('train', r['id'], r['messages']) for r in tr]


@torch.no_grad()
def states(max_tokens=12000):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, DynamicCache
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, device_map={'': 0}, quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16))
    model.eval()
    layers = model.model.layers
    got = {}
    for i, layer in enumerate(layers):
        layer.register_forward_hook(lambda _m, _i, out, i=i: got.__setitem__(i, (out[0] if isinstance(out, tuple) else out)[0, -1].float().cpu()))
    path = S / 'gate_states.pt'
    have = torch.load(path) if path.exists() else dict(X=[], ids=[], split=[])
    done = set(have['ids'])
    t0, n = time.time(), 0
    for split, rid, msgs in requests():
        if rid in done:
            continue
        ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors='pt',
                  add_special_tokens=False).input_ids.to(0)
        if ids.shape[1] > max_tokens:
            continue
        cache = DynamicCache(config=model.config)
        try:
            for s in range(0, ids.shape[1], 2048):
                model(input_ids=ids[:, s:s + 2048], past_key_values=cache, use_cache=True, logits_to_keep=1)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            continue
        del cache
        have['X'].append(torch.stack([got[i] for i in range(len(layers))]).half())
        have['ids'].append(rid)
        have['split'].append(split)
        n += 1
        if n % 50 == 0:
            torch.save(have, path)
            print(f'  {len(have["ids"])} states, {(time.time() - t0) / n:.1f}s each', flush=True)
    torch.save(have, path)
    print(f'STATES_DONE {len(have["ids"])}', flush=True)


def train(rate=0.2, lo=4, hi=60):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    d = torch.load(S / 'gate_states.pt')
    X = torch.stack(d['X']).float()                                     # n x layers x hidden
    lab = json.load(open(S / 'gate_labels.json', encoding='utf-8'))
    dev_j = json.load(open(L / 'dev_answers_base.routed.judged.json', encoding='utf-8'))
    y = np.array([(not lab[i]['correct']) if s == 'train' else (not dev_j[i]['ok']) for i, s in zip(d['ids'], d['split'])], int)
    tr = np.array([s == 'train' for s in d['split']])
    dv = ~tr
    print(f'train {tr.sum()} ({y[tr].sum()} wrong), dev {dv.sum()} ({y[dv].sum()} wrong)', flush=True)
    res = []
    for l in range(lo, min(hi, X.shape[1])):
        A = X[:, l].numpy()
        mu, sd = A[tr].mean(0), A[tr].std(0) + 1e-4
        Z = (A - mu) / sd
        oof = np.zeros(tr.sum())
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(Z[tr], y[tr]):
            clf = LogisticRegression(C=0.01, max_iter=500, class_weight='balanced').fit(Z[tr][a], y[tr][a])
            oof[b] = clf.decision_function(Z[tr][b])
        clf = LogisticRegression(C=0.01, max_iter=500, class_weight='balanced').fit(Z[tr], y[tr])
        dev_s = clf.decision_function(Z[dv])
        res.append((roc_auc_score(y[tr], oof), roc_auc_score(y[dv], dev_s), l, clf, mu, sd, oof, dev_s))
        print(f'  layer {l}: train AUC {res[-1][0]:.3f}  dev AUC {res[-1][1]:.3f}', flush=True)
    best = max(res, key=lambda r: r[0])                                 # chosen on training folds only
    auc_tr, auc_dv, l, clf, mu, sd, oof, dev_s = best
    thr = float(np.quantile(oof, 1 - rate))
    fire = dev_s > thr
    dev_ids = [i for i, s in zip(d['ids'], d['split']) if s == 'dev']
    print(f'gate layer {l}: train AUC {auc_tr:.3f}, dev AUC {auc_dv:.3f}; threshold fires on {rate:.0%} of training '
          f'requests and {fire.mean():.0%} of dev ({fire.sum()}), of which {y[dv][fire].sum()} were wrong in v156 '
          f'(base rate {y[dv].mean():.0%})', flush=True)
    w = torch.tensor(clf.coef_[0] / sd, dtype=torch.float32)
    b = float(clf.intercept_[0] - (clf.coef_[0] * mu / sd).sum())
    torch.save(dict(layer=l, w=w, b=b, thr=thr, train_auc=auc_tr, dev_auc=auc_dv,
                    fired=[i for i, f in zip(dev_ids, fire) if f]), S / 'gate.pt')
    json.dump([i for i, f in zip(dev_ids, fire) if f], open(S / 'gate_fired_dev.json', 'w'))
    print(f'GATE_DONE -> {S / "gate.pt"}', flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['states', 'train'])
    ap.add_argument('--rate', type=float, default=0.2)
    a = ap.parse_args()
    states() if a.cmd == 'states' else train(a.rate)
