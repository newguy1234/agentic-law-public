"""Synthetic colour-bar / axis tick labels for the figure OCR: scientific notation ("1.0E-09", "5.8e+04"), decimals,
integers, and "10" with a superscript exponent (labelled as "10<exp>" -> e.g. "10-7" so the merged-power reader
handles it). Rendered with PyMuPDF's built-in fonts at figure-label sizes, then degraded like real crops.

    python optimizer/ocr_synth.py --n 40000 --out data/ocr/ticks.npz
"""
import argparse
import random

import numpy as np
import pymupdf
from PIL import Image

from ocr_data import degrade, to_input

FONTS = ['helv', 'tiro', 'cour', 'hebo', 'tibo']


def label(rng):
    k = rng.random()
    if k < 0.3:
        m = rng.choice(['%.1f', '%.2f', '%.0f', '%.3f']) % rng.uniform(1, 9.99)
        e = rng.randint(-15, 15)
        return f"{m}{rng.choice(['E', 'e'])}{'+' if e >= 0 and rng.random() < 0.8 else ''}{e:0{rng.choice([1, 2, 3])}d}" \
            if e >= 0 else f"{m}{rng.choice(['E', 'e'])}-{abs(e):0{rng.choice([1, 2])}d}", None
    if k < 0.5:
        return ('%.' + str(rng.choice([0, 1, 2, 3, 4])) + 'f') % rng.choice([rng.uniform(0, 10), rng.uniform(0, 1000), rng.uniform(0, 1)]), None
    if k < 0.65:
        return str(rng.randint(-50, 5000)), None
    e = rng.randint(-15, 18)
    return '10', str(e)  # superscript exponent drawn separately


def render(rng):
    base, sup = label(rng)
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=40)
    font = rng.choice(FONTS)
    size = rng.uniform(6, 11)
    x, y = 5, 25
    prefix = rng.choice(['', '', '', '×', 'x']) if sup else ''
    text = prefix + base
    page.insert_text((x, y), text, fontname=font, fontsize=size)
    gold = text
    if sup:
        w = pymupdf.get_text_length(text, fontname=font, fontsize=size)
        page.insert_text((x + w + 0.5, y - size * 0.45), sup, fontname=font, fontsize=size * 0.65)
        gold = text + sup  # merged reading, e.g. "10-7"; _merged_powers turns it into 10**-7
    pix = page.get_pixmap(dpi=rng.choice([110, 150, 200]), colorspace=pymupdf.csGRAY)
    img = Image.frombytes('L', (pix.width, pix.height), pix.samples)
    a = np.asarray(img)
    ys, xs = np.where(a < 200)
    if not len(ys):
        return None, None
    pad = rng.randint(1, 4)
    img = img.crop((max(0, xs.min() - pad), max(0, ys.min() - pad), xs.max() + pad + 1, ys.max() + pad + 1))
    gold = gold.replace('−', '-')
    return to_input(degrade(img, rng)), gold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--out', default='data/ocr/ticks.npz')
    args = ap.parse_args()
    rng = random.Random(11)
    X, Y = [], []
    while len(X) < args.n:
        x, y = render(rng)
        if x is not None and len(y) <= 20:
            X.append(x)
            Y.append(y)
    np.savez_compressed(args.out, x=np.stack(X), y=np.array(Y, dtype=object), g=np.full(len(X), -1))
    print('saved', len(X), 'synthetic tick labels; examples', Y[:12])


if __name__ == '__main__':
    main()
