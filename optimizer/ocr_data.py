"""Labelled word images for a small OCR model, taken from the PDFs themselves: pages are rendered to pixels and each
word's crop is labelled with the PDF's own text layer (no human or LLM labelling). Crops are degraded to look like
labels inside raster figures (low resolution, blur, JPEG, contrast, coloured backgrounds).

    python optimizer/ocr_data.py --out data/ocr/words.npz --per-pdf 400
"""
import argparse
import glob
import io
import random
import re

import numpy as np
import pymupdf
from PIL import Image, ImageFilter

CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ.,:;-+()/%°^×*=<>[]'µ_"
H, W = 32, 160  # model input


def norm(word):
    word = word.replace('−', '-').replace('–', '-').replace('μ', 'µ').replace('×', '×')
    return word if word and all(c in CHARSET for c in word) and len(word) <= 20 else None


def degrade(img, rng):
    """Make a clean crop look like text inside a raster figure."""
    w, h = img.size
    s = rng.uniform(0.35, 1.0)  # figures are often rendered small
    img = img.resize((max(4, int(w * s)), max(4, int(h * s))), Image.BILINEAR).resize((w, h), Image.BILINEAR)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.2, 1.0)))
    a = np.asarray(img.convert('L'), dtype=np.float32)
    if rng.random() < 0.4:  # coloured / grey background, lighter ink
        bg, ink = rng.uniform(120, 255), rng.uniform(0, 110)
        a = ink + (a / 255.0) * (bg - ink)
    if rng.random() < 0.5:
        buf = io.BytesIO()
        Image.fromarray(a.clip(0, 255).astype(np.uint8)).save(buf, 'JPEG', quality=int(rng.uniform(25, 80)))
        a = np.asarray(Image.open(buf).convert('L'), dtype=np.float32)
    if rng.random() < 0.15:
        a = 255 - a  # light text on dark background
    return a


def to_input(a):
    """Grey array -> fixed (H, W) float tensor input, aspect kept, padded right."""
    img = Image.fromarray(a.clip(0, 255).astype(np.uint8))
    w = max(1, min(W, round(img.width * H / max(1, img.height))))
    img = img.resize((w, H), Image.BILINEAR)
    out = np.full((H, W), 255, dtype=np.uint8)
    out[:, :w] = np.asarray(img)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='data/ocr/words.npz')
    ap.add_argument('--per-pdf', type=int, default=400)
    ap.add_argument('--glob', default='data/eval_corpus/public_complete/**/*.pdf')
    args = ap.parse_args()
    rng = random.Random(20261016)
    pdfs = sorted(glob.glob(args.glob, recursive=True))
    rng.shuffle(pdfs)
    X, Y, G = [], [], []
    for gi, p in enumerate(pdfs):
        try:
            doc = pymupdf.open(p)
        except Exception:
            continue
        words = []
        for pno in range(len(doc)):
            for w in doc[pno].get_text('words'):
                t = norm(w[4])
                if t:
                    words.append((pno, w[:4], t))
        rng.shuffle(words)
        # bias toward numbers and short labels, which figure labels mostly are
        words.sort(key=lambda x: (not re.search(r'\d', x[2]), rng.random()))
        pages = {}
        for pno, box, t in words[:args.per_pdf]:
            if pno not in pages:
                pages[pno] = doc[pno].get_pixmap(dpi=rng.choice([110, 150, 200]), colorspace=pymupdf.csGRAY)
            pix = pages[pno]
            sx = pix.width / doc[pno].rect.width
            x0, y0, x1, y1 = [v * sx for v in box]
            pad = rng.uniform(0.5, 2.5) * sx
            x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(pix.width, x1 + pad), min(pix.height, y1 + pad)
            if x1 - x0 < 3 or y1 - y0 < 4:
                continue
            img = Image.frombytes('L', (pix.width, pix.height), pix.samples).crop((int(x0), int(y0), int(x1) + 1, int(y1) + 1))
            X.append(to_input(degrade(img, rng)))
            Y.append(t)
            G.append(gi)
        if gi % 20 == 0:
            print(gi, len(pdfs), len(X), flush=True)
    np.savez_compressed(args.out, x=np.stack(X), y=np.array(Y, dtype=object), g=np.array(G))
    print('saved', len(X), 'word images from', len(pdfs), 'PDFs to', args.out)


if __name__ == '__main__':
    main()
