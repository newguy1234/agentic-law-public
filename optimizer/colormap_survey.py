"""Run the colour-map decoder over every raster figure of the facility PDFs; report how many decode and print each
result with its caption so it can be checked against values the paper states.

    python optimizer/colormap_survey.py [--out results/colormap_survey.md]
"""
import argparse
import glob
import re
import sys
import time
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figure_colormap as fc  # noqa: E402
from figure_index import _CAPTION, _blocks  # noqa: E402


def caption_for(page, rect):
    best = None
    for b in _blocks(page):
        if _CAPTION.match(b['text']) and b['bbox'][1] >= rect.y1 - 5:
            d = b['bbox'][1] - rect.y1
            if best is None or d < best[0]:
                best = (d, b['text'])
    return best[1][:160] if best else ''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='results/colormap_survey.md')
    args = ap.parse_args()
    pdfs = [p for p in sorted(glob.glob('data/eval_corpus/public_complete/**/*.pdf', recursive=True))
            if re.search(r'(?i)dones|ifmif|lithium|neutron|deuteron|shield|eveda|lipac|tritium|remote|beam', p)]
    lines, n_img, n_dec, t0 = [], 0, 0, time.time()
    for p in pdfs:
        doc = pymupdf.open(p)
        for pno, page in enumerate(doc, 1):
            for info in page.get_image_info():
                R = pymupdf.Rect(info['bbox'])
                if R.width < 80 or R.height < 60:
                    continue
                n_img += 1
                try:
                    res = fc.decode(page, R)
                except Exception as e:
                    res = []
                if res:
                    n_dec += 1
                    lines.append(f'- {Path(p).name[:50]} p{pno}: {caption_for(page, R)}\n  -> {fc.describe(res)}')
    head = f'{n_dec} of {n_img} raster images decoded as colour maps ({len(pdfs)} PDFs, {time.time() - t0:.0f}s)'
    Path(args.out).write_text(head + '\n\n' + '\n'.join(lines), encoding='utf-8')
    print(head)


if __name__ == '__main__':
    main()
