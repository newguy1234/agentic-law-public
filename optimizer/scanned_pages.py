"""Pages with ink but (almost) no text layer: scanned pages or outlined text, invisible to retrieval.

    python optimizer/scanned_pages.py [pdf_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pymupdf

ROOT = Path(__file__).resolve().parents[1]


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/eval_corpus/public_complete/clean'
    sys.stdout.reconfigure(encoding='utf-8')
    for f in sorted(d.glob('*.pdf')):
        with pymupdf.open(f) as doc:
            bad = []
            for pno, page in enumerate(doc):
                words = len(page.get_text('words'))
                if words > 60:
                    continue
                pix = page.get_pixmap(dpi=30, colorspace=pymupdf.csGRAY)
                a = np.frombuffer(pix.samples, dtype=np.uint8)
                dark = float((a < 140).mean())
                if dark > 0.04:
                    bad.append((pno, words, round(dark, 3)))
            if bad:
                print(f'{f.name[:70]} pages={len(doc)} textless={len(bad)}: {bad[:12]}')


if __name__ == '__main__':
    main()
