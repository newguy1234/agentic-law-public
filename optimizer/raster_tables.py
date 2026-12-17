"""Find tables printed as images (no text layer): a "Table N" caption with a raster image next to it that holds almost no
extractable words. Their values are invisible to retrieval, so they are candidates for verified notes (figure_atlas.py).

    python optimizer/raster_tables.py [pdf_dir]      # lists file, page (0-based), table, image area share, noted?
"""
import json
import re
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
_CAP = re.compile(r'^\s*(Table|TABLE)\s+([IVX\d]+)\b')


def raster_tables(path):
    """Captions "Table N" whose body (the region just below the caption, in its column) has almost no extractable
    words but holds an image or drawn glyphs/rules: the table exists only as pixels or outlines."""
    out = []
    with pymupdf.open(path) as doc:
        for pno, page in enumerate(doc):
            blocks = page.get_text('blocks')
            caps = [b for b in blocks if _CAP.match(b[4])]
            if not caps:
                continue
            words = [pymupdf.Rect(w[:4]) for w in page.get_text('words')]
            for b in caps:
                cap = pymupdf.Rect(b[:4])
                x0, x1 = cap.x0 - 5, max(cap.x1, cap.x0 + 0.4 * page.rect.width)
                best, visible = 0.0, False
                for side in ('below', 'above'):  # caption above (IEEE, Elsevier) or below (ICML) its table
                    par = [o for o in blocks if o[0] < x1 and o[2] > x0 and len(o[4].split()) > 25]
                    if side == 'below':
                        ends = [o[1] for o in par if o[1] > cap.y1 + 15]
                        body = pymupdf.Rect(x0, cap.y1 + 2, x1, min([cap.y1 + 320, page.rect.y1 - 30] + ends))
                    else:
                        ends = [o[3] for o in par if o[3] < cap.y0 - 15]
                        body = pymupdf.Rect(x0, max([cap.y0 - 320, 30] + ends), x1, cap.y0 - 2)
                    if body.height < 40:
                        continue
                    nums = sum(1 for w in page.get_text('words', clip=body) if re.search(r'\d', w[4]))
                    if nums >= 3:
                        visible = True  # the table's values are in the text layer (the other side may be a figure)
                        break
                    best = max(best, _uncovered_ink(page, body, words))
                if best > 0.02 and not visible:
                    out.append(dict(page=pno, table=' '.join(_CAP.match(b[4]).groups()),
                                    caption=' '.join(b[4].split())[:120], area=round(best, 3)))
    return out


def _uncovered_ink(page, body, words, dpi=72):
    """Share of the region's pixels that are dark but lie outside every text-layer word box: glyphs drawn as pixels
    (raster tables) or as Type3/outline fonts with no extractable text. Thin table rules contribute little."""
    import numpy as np
    pix = page.get_pixmap(dpi=dpi, clip=body, colorspace=pymupdf.csGRAY)
    a = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    dark = a < 160
    s = dpi / 72.0
    for w in words:
        if not w.intersects(body):
            continue
        c0, r0 = int((w.x0 - body.x0) * s) - 1, int((w.y0 - body.y0) * s) - 1
        c1, r1 = int((w.x1 - body.x0) * s) + 2, int((w.y1 - body.y0) * s) + 2
        dark[max(r0, 0):max(r1, 0), max(c0, 0):max(c1, 0)] = False
    # remove long straight rules (rows/columns that are mostly dark)
    dark[dark.mean(axis=1) > 0.5, :] = False
    dark[:, dark.mean(axis=0) > 0.5] = False
    return float(dark.mean())


def main():
    d = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / 'data/eval_corpus/dones_pdfs'
    notes = json.loads((ROOT / 'data/figure_notes/notes.json').read_text(encoding='utf-8'))
    noted = {(n['file'], n['figure'].replace('.', '').replace(' ', '').lower()) for n in notes}
    sys.stdout.reconfigure(encoding='utf-8')
    total = 0
    for f in sorted(d.glob('*.pdf')):
        try:
            rows = raster_tables(f)
        except Exception as e:
            print('ERR', f.name, e)
            continue
        for r in rows:
            total += 1
            key = (f.name, r['table'].replace(' ', '').lower())
            print(f"{'NOTED ' if key in noted else 'TODO  '}{f.name[:60]} p{r['page']} {r['table']} area={r['area']} | {r['caption']}")
    print(total, 'raster tables')


if __name__ == '__main__':
    main()
