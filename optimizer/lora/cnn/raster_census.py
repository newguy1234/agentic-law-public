"""How much figure content is invisible to the text pipeline? For every captioned figure in the dev corpora, is its
body a raster image, and does the package's figure passage get any text from inside it?
Raster figures with no text inside are what an image model (OCR / chart reader) would add; everything else the
package already turns into text (figure_index.py).

    python optimizer/lora/cnn/raster_census.py
"""
import json
import sys
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'dist/submission_v156_v153_tableskip_candidate'))
import figure_index as fi  # noqa: E402


def census(pdf):
    doc = fitz.open(pdf)
    rows = []
    for page in doc:
        caps = [b for b in fi._blocks(page) if fi._CAPTION.match(b['text'])]
        if not caps:
            continue
        log = []
        try:
            log = page.get_bboxlog()
        except Exception:
            pass
        rects = fi._graphic_rects(page)
        for cap in caps:
            region = fi._region(cap['bbox'], rects, page.rect)
            if region is None:
                continue
            area = max((region[2] - region[0]) * (region[3] - region[1]), 1)
            img = sum(max(0, min(r[2], region[2]) - max(r[0], region[0])) * max(0, min(r[3], region[3]) - max(r[1], region[1]))
                      for k, r in log if k in ('fill-image', 'fill-imgmask'))
            words = [w for w in page.get_text('text', clip=region).split() if w not in set(cap['text'].split())]
            rows.append(dict(raster=img / area > 0.5, words=len(words)))
    return rows


def main():
    out = {}
    for name in ('public_complete', 'dones_complete'):
        pdfs = sorted((ROOT / 'data/eval_corpus' / name / 'clean').rglob('*.pdf'))
        rows = []
        for p in pdfs:
            try:
                rows += census(p)
            except Exception as e:
                print('skip', p.name, e)
        n = len(rows)
        r = [x for x in rows if x['raster']]
        r0 = [x for x in r if x['words'] < 5]
        out[name] = dict(pdfs=len(pdfs), figures=n, raster=len(r), raster_no_text=len(r0),
                         vector_or_mixed_with_text=sum(1 for x in rows if not x['raster'] and x['words'] >= 5))
        print(name, out[name], flush=True)
    (ROOT / 'results/lora/figure/raster_census.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
