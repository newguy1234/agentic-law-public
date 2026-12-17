"""v91 = v90 + colour-map reading for raster figures (figure_colormap.py + the small label OCR, ocr_crnn.pt, 6 MB):
each raster image with a readable colour bar gets one passage "[Colour scale read from the image, page N] <caption>
<range, maximum, where>". Fail-safe: any error skips it; at most COLORMAP_SECONDS per document.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

HOOK = '''            if FIGURE_COLORMAP:
                # Raster colour maps (dose/flux/damage maps): read the colour bar with the bundled label OCR and map the
                # pixels to values; model-free apart from a 6 MB CRNN, fail-safe, time-capped per document.
                try:
                    import time as _t
                    from figure_colormap import colormap_passages
                    tables += colormap_passages(doc, seconds=COLORMAP_SECONDS)
                except Exception as e:
                    print(f"[rag] colour maps skipped for {path.name}: {e!r}")
'''

PASSAGES = '''

def _caption_below(page, rect):
    from figure_index import _CAPTION, _blocks
    best = None
    for b in _blocks(page):
        if _CAPTION.match(b['text']) and b['bbox'][1] >= rect.y1 - 5:
            d = b['bbox'][1] - rect.y1
            if d < 120 and (best is None or d < best[0]):
                best = (d, b['text'])
    return best[1][:300] if best else ''


def colormap_passages(doc, seconds=20.0, min_w=80, min_h=60):
    """One passage per raster image whose colour bar can be read (see decode); stops after `seconds`."""
    import time
    import pymupdf
    t0 = time.time()
    out = []
    for pno, page in enumerate(doc, 1):
        for info in page.get_image_info():
            if time.time() - t0 > seconds:
                return out
            R = pymupdf.Rect(info['bbox'])
            if R.width < min_w or R.height < min_h:
                continue
            try:
                res = decode(page, R)
            except Exception:
                continue
            if res:
                out.append(f"[Colour scale read from the image, page {pno}] {_caption_below(page, R)} {describe(res)} "
                           f"(approximate values read automatically from the figure's colour bar)")
    return out
'''


def main():
    src, dst = ROOT / 'dist/submission_v90_intent_candidate', ROOT / 'dist/submission_v91_colormap_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('figure_ocr.py', 'ocr_data.py', 'ocr_train.py'):
        shutil.copy(ROOT / 'optimizer' / f, dst / f)
    shutil.copy(ROOT / 'data/ocr/ocr_crnn.pt', dst / 'ocr_crnn.pt')
    cm = (ROOT / 'optimizer/figure_colormap.py').read_text(encoding='utf-8')
    (dst / 'figure_colormap.py').write_text(cm.split("\nif __name__ == '__main__':")[0] + PASSAGES, encoding='utf-8')
    # the training script must not change CUDA visibility on import inside the server process
    t = (dst / 'ocr_train.py').read_text(encoding='utf-8')
    assert "os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')" in t
    (dst / 'ocr_train.py').write_text(t.replace("os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')", "pass  # no CUDA change in the package"), encoding='utf-8')
    # bundled weights next to the module; CPU inference with few threads (runs inside parse workers)
    o = (dst / 'figure_ocr.py').read_text(encoding='utf-8')
    old = "        ck = torch.load(path or Path(__file__).resolve().parents[1] / 'data/ocr/ocr_crnn.pt', map_location='cpu')"
    assert old in o
    o = o.replace(old, "        torch.set_num_threads(2)\n"
                       "        ck = torch.load(path or Path(__file__).resolve().parent / 'ocr_crnn.pt', map_location='cpu', weights_only=False)")
    (dst / 'figure_ocr.py').write_text(o, encoding='utf-8')
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nFIGURE_COLORMAP = True  # read raster colour maps (figure_colormap.py + ocr_crnn.pt)'
                  '\nCOLORMAP_SECONDS = 40.0  # cap per document (documents parse in parallel workers)')
    old = '            if FIGURE_DATA:\n'
    assert s.count(old) == 1
    s = s.replace(old, HOOK + old)
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()

