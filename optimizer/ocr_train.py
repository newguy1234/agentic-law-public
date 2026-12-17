"""Train the small figure-label OCR (CRNN + CTC, PyTorch only) on data/ocr/words.npz; every 10th PDF is held out.
CPU only (CUDA_VISIBLE_DEVICES=''), see memory note on torch CUDA after Ollama.

    python optimizer/ocr_train.py --epochs 12 --out data/ocr/ocr_crnn.pt
"""
import argparse
import os
import time

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import numpy as np
import torch
import torch.nn as nn

from ocr_data import CHARSET, H, W

IDX = {c: i + 1 for i, c in enumerate(CHARSET)}  # 0 = CTC blank


class CRNN(nn.Module):
    def __init__(self, n_class=len(CHARSET) + 1):
        super().__init__()

        def block(i, o, pool):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True)] + ([nn.MaxPool2d(pool)] if pool else [])
        self.cnn = nn.Sequential(*block(1, 32, (2, 2)), *block(32, 64, (2, 2)), *block(64, 128, None),
                                 *block(128, 128, (2, 1)), *block(128, 192, (2, 1)), *block(192, 192, (2, 1)))
        self.rnn = nn.LSTM(192, 128, num_layers=2, bidirectional=True, batch_first=True, dropout=0.1)
        self.fc = nn.Linear(256, n_class)

    def forward(self, x):  # x: (B, 1, 32, 160) in [0, 1], dark text on light
        f = self.cnn(x)                    # (B, 192, 1, 40)
        f = f.squeeze(2).permute(0, 2, 1)  # (B, 40, 192)
        return self.fc(self.rnn(f)[0])     # (B, 40, C)


def decode(logits):
    out = []
    for seq in logits.argmax(-1).tolist():
        s, prev = [], 0
        for k in seq:
            if k != prev and k != 0:
                s.append(CHARSET[k - 1])
            prev = k
        out.append(''.join(s))
    return out


def cer(pred, gold):
    import difflib
    errs = sum(max(len(g), len(p)) - sum(b.size for b in difflib.SequenceMatcher(None, p, g).get_matching_blocks())
               for p, g in zip(pred, gold))
    return errs / max(1, sum(len(g) for g in gold))


def batches(x, y, idx, bs, rng):
    idx = idx.copy()
    rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        xb = torch.from_numpy(x[j].astype(np.float32) / 255.0).unsqueeze(1)
        # light text on dark crops: normalise to dark-on-light by mean
        flip = xb.mean(dim=(1, 2, 3)) < 0.5
        xb[flip] = 1 - xb[flip]
        targets = [torch.tensor([IDX[c] for c in y[k]]) for k in j]
        yield xb, targets, [y[k] for k in j]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/ocr/words.npz')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--out', default='data/ocr/ocr_crnn.pt')
    ap.add_argument('--extra', help='extra npz (e.g. synthetic ticks, g=-1); 10%% held out')
    ap.add_argument('--init', help='checkpoint to fine-tune from')
    ap.add_argument('--lr', type=float, default=2e-3)
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    d = np.load(args.data, allow_pickle=True)
    x, y, g = d['x'], d['y'], d['g']
    if args.extra:
        e = np.load(args.extra, allow_pickle=True)
        ge = np.where(np.arange(len(e['y'])) % 10 == 0, -10, -1)  # -10: held-out synthetic
        x, y, g = np.concatenate([x, e['x']]), np.concatenate([y, e['y']]), np.concatenate([g, ge])
    test = np.where((g % 10 == 0) & (g >= 0))[0]
    synth_test = np.where(g == -10)[0]
    train = np.where(((g % 10 != 0) & (g >= 0)) | (g == -1))[0]
    print(f'train {len(train)} test {len(test)} (held-out PDFs) synthetic test {len(synth_test)}', flush=True)
    model = CRNN()
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location='cpu')['state'])
    print('parameters', sum(p.numel() for p in model.parameters()), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.epochs * (len(train) // 128 + 1))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    rng = np.random.default_rng(0)
    best = 9.0
    for ep in range(args.epochs):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for xb, targets, _ in batches(x, y, train, 128, rng):
            logits = model(xb).log_softmax(-1).permute(1, 0, 2)  # (T, B, C)
            loss = ctc(logits, torch.cat(targets), torch.full((xb.size(0),), logits.size(0), dtype=torch.long),
                       torch.tensor([len(t) for t in targets]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * xb.size(0)
            n += xb.size(0)
        model.eval()
        preds, golds = [], []
        with torch.no_grad():
            for xb, _, gold in batches(x, y, test, 256, rng):
                preds += decode(model(xb))
                golds += gold
        c = cer(preds, golds)
        acc = sum(p == q for p, q in zip(preds, golds)) / len(golds)
        num = [(p, q) for p, q in zip(preds, golds) if any(ch.isdigit() for ch in q)]
        nacc = sum(p == q for p, q in num) / max(1, len(num))
        sacc = ''
        if len(synth_test):
            sp, sg = [], []
            with torch.no_grad():
                for xb, _, gold in batches(x, y, synth_test, 256, rng):
                    sp += decode(model(xb))
                    sg += gold
            sacc = f'  synthetic tick acc {sum(p == q for p, q in zip(sp, sg)) / len(sg):.3f}'
        print(f'epoch {ep + 1}: loss {tot / n:.3f}  held-out CER {c:.3f}  word acc {acc:.3f}  numeric word acc {nacc:.3f}{sacc}  '
              f'({time.time() - t0:.0f}s)', flush=True)
        if c < best:
            best = c
            torch.save({'state': model.state_dict(), 'charset': CHARSET, 'h': H, 'w': W}, args.out)
    print('best held-out CER', round(best, 4), 'saved', args.out, os.path.getsize(args.out) // 1024, 'KB')


if __name__ == '__main__':
    main()
