"""Read the text printed inside raster figures (colour-bar ticks, axis numbers, part labels) with classical detection
+ the small CRNN from optimizer/ocr_train.py. No OCR package and no external model: numpy, scipy, PIL, torch.

Detection: grey image -> local-contrast binarisation -> connected components of character size -> components merged
into words by shared baseline and small gaps. Recognition: each word box -> CRNN -> kept if confident.

    python optimizer/figure_ocr.py eval           # end-to-end on figures whose text is also in the PDF text layer
    python optimizer/figure_ocr.py read <pdf> <page> # words read inside that page's raster images
"""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ocr_data import CHARSET, H, W, to_input  # noqa: E402

_MODEL = None


def model(path=None):
    global _MODEL
    if _MODEL is None:
        import torch
        from ocr_train import CRNN
        ck = torch.load(path or Path(__file__).resolve().parents[1] / 'data/ocr/ocr_crnn.pt', map_location='cpu')
        m = CRNN()
        m.load_state_dict(ck['state'])
        m.eval()
        _MODEL = m
    return _MODEL


def detect_words(gray):
    """Word boxes (x0, y0, x1, y1) in a grey uint8 image."""
    a = gray.astype(np.float32)
    local = ndimage.uniform_filter(a, size=25)
    dark = a < local - 18          # dark text on lighter surroundings
    light = a > local + 18         # light text on darker surroundings
    boxes = []
    for mask in (dark, light):
        lab, n = ndimage.label(mask)
        for sl in ndimage.find_objects(lab):
            if sl is None:
                continue
            h, w = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
            if 5 <= h <= 40 and 1 <= w <= 40 and w <= 3 * h:
                boxes.append([sl[1].start, sl[0].start, sl[1].stop, sl[0].stop])
    boxes.sort(key=lambda b: (b[1], b[0]))
    words = []
    for b in sorted(boxes, key=lambda b: b[0]):
        for wd in words:
            hb, hw = b[3] - b[1], wd[3] - wd[1]
            overlap = min(b[3], wd[3]) - max(b[1], wd[1])
            if overlap > 0.5 * min(hb, hw) and 0.5 < hb / max(1, hw) < 2 and b[0] - wd[2] < 0.6 * max(hb, hw):
                wd[0], wd[1], wd[2], wd[3] = min(wd[0], b[0]), min(wd[1], b[1]), max(wd[2], b[2]), max(wd[3], b[3])
                break
        else:
            words.append(list(b))
    return [tuple(w) for w in words if (w[2] - w[0]) >= 4]


def recognise(gray, boxes, min_conf=0.75):
    import torch
    from ocr_train import decode
    if not boxes:
        return []
    crops = []
    for x0, y0, x1, y1 in boxes:
        pad = 2
        c = gray[max(0, y0 - pad):y1 + pad, max(0, x0 - pad):x1 + pad]
        crops.append(to_input(c.astype(np.float32)))
    xb = torch.from_numpy(np.stack(crops).astype(np.float32) / 255.0).unsqueeze(1)
    flip = xb.mean(dim=(1, 2, 3)) < 0.5
    xb[flip] = 1 - xb[flip]
    with torch.no_grad():
        logits = model()(xb).softmax(-1)
    texts = decode(logits)
    conf = logits.max(-1).values.mean(-1).tolist()
    return [(t, round(c, 3), b) for t, c, b in zip(texts, conf, boxes) if t and c >= min_conf]


def read_region(page, rect, dpi=200):
    import pymupdf
    pix = page.get_pixmap(dpi=dpi, clip=rect, colorspace=pymupdf.csGRAY)
    gray = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return recognise(gray, detect_words(gray)), pix.width / rect.width


def evaluate(n_pages=60):
    """Rasterise figure regions whose labels are ALSO in the text layer and compare."""
    import glob
    import random
    import pymupdf
    from figure_index import _CAPTION, _blocks, _graphic_rects, _region
    rng = random.Random(7)
    pdfs = sorted(glob.glob('data/eval_corpus/public_complete/**/*.pdf', recursive=True))
    rng.shuffle(pdfs)
    found = total = correct = predicted = 0
    shown = 0
    for p in pdfs:
        doc = pymupdf.open(p)
        for page in doc:
            for b in _blocks(page):
                if not _CAPTION.match(b['text']):
                    continue
                reg = _region(b['bbox'], _graphic_rects(page), page.rect)
                if not reg:
                    continue
                R = pymupdf.Rect(reg)
                gold = [w[4] for w in page.get_text('words', clip=R) if re.fullmatch(r'[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|[A-Za-z]{3,}', w[4])]
                if len(gold) < 4:
                    continue
                words, _ = read_region(page, R)
                pred = [t for t, c, _ in words]
                gs = set(gold)
                total += len(gs)
                found += len(gs & set(pred))
                predicted += len(pred)
                correct += sum(1 for t in pred if t in gs)
                if shown < 4:
                    shown += 1
                    print(Path(p).name[:40], 'gold', gold[:10], '\n   read', pred[:12])
                n_pages -= 1
                if n_pages <= 0:
                    print(f'recall {found / max(1, total):.3f}  precision {correct / max(1, predicted):.3f}  '
                          f'(gold words {total}, read {predicted})')
                    return


if __name__ == '__main__':
    if sys.argv[1] == 'eval':
        evaluate()
    else:
        import pymupdf
        d = pymupdf.open(sys.argv[2])
        pg = d[int(sys.argv[3]) - 1]
        for info in pg.get_image_info():
            words, _ = read_region(pg, pymupdf.Rect(info['bbox']))
            print([(t, c) for t, c, _ in words])
