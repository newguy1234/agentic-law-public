"""Can a small CNN over the layer stack predict a wrong answer better than the linear probe?

Prerequisite for CNN-based steering: steering by the gradient of a non-linear wrong-answer classifier (RE-Control,
Kong et al. 2024 style) only makes sense if the classifier is clearly better than the linear direction.
Data: style/gate_states.pt (last-prompt-position states, 64 layers x 5120, 439 training + 135 AI dev requests),
labels style/gate_labels.json (training) and v156 routed dev verdicts. CPU only.
Each layer is reduced to 32 dims by PCA fitted on the training fold; models:
  linear   logistic regression on all 64x32 features
  cnn      1-D conv over the layer axis (32 channels in), two conv layers, global max pool, linear head
5-fold cross-validated AUC on training requests, then trained on all training requests and scored on dev.
"""
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / 'results/lora/style'
torch.manual_seed(0)


def load():
    d = torch.load(S / 'gate_states.pt', map_location='cpu')
    lab = json.loads((S / 'gate_labels.json').read_text(encoding='utf-8'))
    dev = json.loads((ROOT / 'results/lora/dev_answers_base.routed.judged.json').read_text(encoding='utf-8'))
    X, y, sp = [], [], []
    for x, i, s in zip(d['X'], d['ids'], d['split']):
        ok = lab[i]['correct'] if s == 'train' else dev[i]['ok']
        X.append(x.float().numpy()); y.append(0 if ok else 1); sp.append(s)
    return np.stack(X), np.array(y), np.array(sp)


def pca_fit(X, k=32):
    mu = X.mean(0)                                   # layers x hidden
    comps = []
    for l in range(X.shape[1]):
        _, _, vt = np.linalg.svd(X[:, l] - mu[l], full_matrices=False)
        comps.append(vt[:k])
    return mu, np.stack(comps)                       # layers x k x hidden


def pca_apply(X, mu, comps):
    Z = np.einsum('nlh,lkh->nlk', X - mu, comps)
    return (Z / (Z.std(0, keepdims=True) + 1e-6)).astype(np.float32)


class CNN(torch.nn.Module):
    def __init__(self, k=32, c=32):
        super().__init__()
        self.net = torch.nn.Sequential(torch.nn.Dropout(0.3), torch.nn.Conv1d(k, c, 5, padding=2), torch.nn.GELU(),
                                       torch.nn.Dropout(0.3), torch.nn.Conv1d(c, c, 5, padding=2), torch.nn.GELU())
        self.head = torch.nn.Linear(c, 1)

    def forward(self, z):                            # n x layers x k
        h = self.net(z.transpose(1, 2))              # n x c x layers
        return self.head(h.max(-1).values).squeeze(-1)


def fit_cnn(Z, y, epochs=60):
    m = CNN(Z.shape[2])
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    Zt, yt = torch.tensor(Z), torch.tensor(y, dtype=torch.float32)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    for _ in range(epochs):
        m.train()
        for idx in torch.randperm(len(Zt)).split(32):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(m(Zt[idx]), yt[idx], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m


def scores(kind, Ztr, ytr, Zte):
    if kind == 'linear':
        clf = LogisticRegression(C=0.01, max_iter=3000, class_weight='balanced').fit(Ztr.reshape(len(Ztr), -1), ytr)
        return clf.decision_function(Zte.reshape(len(Zte), -1))
    m = fit_cnn(Ztr, ytr)
    with torch.no_grad():
        return m(torch.tensor(Zte)).numpy()


def main():
    X, y, sp = load()
    tr, de = sp == 'train', sp == 'dev'
    Xtr, ytr, Xde, yde = X[tr], y[tr], X[de], y[de]
    print(f'training {len(ytr)} ({ytr.mean():.0%} wrong), dev {len(yde)} ({yde.mean():.0%} wrong)')
    for kind in ('linear', 'cnn'):
        aucs = []
        for f, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=0).split(Xtr, ytr)):
            mu, comps = pca_fit(Xtr[a])
            aucs.append(roc_auc_score(ytr[b], scores(kind, pca_apply(Xtr[a], mu, comps), ytr[a], pca_apply(Xtr[b], mu, comps))))
        mu, comps = pca_fit(Xtr)
        dev_auc = roc_auc_score(yde, scores(kind, pca_apply(Xtr, mu, comps), ytr, pca_apply(Xde, mu, comps)))
        print(f'{kind:6}: training 5-fold AUC {np.mean(aucs):.3f} (folds {", ".join(f"{a:.2f}" for a in aucs)}); dev AUC {dev_auc:.3f}', flush=True)


if __name__ == '__main__':
    main()
