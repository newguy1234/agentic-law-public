"""Read raster figures with Florence-2-base (native transformers, CPU) so their content can become text.

For every captioned figure in the dev corpora whose body is a raster image with no extractable text (raster_census.py),
crop the figure region from the page, then run Florence-2 OCR and a detailed caption on it.

    python optimizer/lora/cnn/florence_figures.py [--limit N] [--corpus public_complete]
Writes results/lora/figure/florence.jsonl (one row per figure; resumes by skipping figures already done).
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

import fitz
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'dist/submission_v156_v153_tableskip_candidate'))
import figure_index as fi  # noqa: E402

MODEL = ROOT / 'models/florence2_base'
OUT = ROOT / 'results/lora/figure/florence.jsonl'


def raster_figures(pdf):
    doc = fitz.open(pdf)
    for page in doc:
        caps = [b for b in fi._blocks(page) if fi._CAPTION.match(b['text'])]
        if not caps:
            continue
        try:
            log = page.get_bboxlog()
        except Exception:
            log = []
        rects = fi._graphic_rects(page)
        for cap in caps:
            region = fi._region(cap['bbox'], rects, page.rect)
            if region is None:
                continue
            area = max((region[2] - region[0]) * (region[3] - region[1]), 1)
            img = sum(max(0, min(r[2], region[2]) - max(r[0], region[0])) * max(0, min(r[3], region[3]) - max(r[1], region[1]))
                      for k, r in log if k in ('fill-image', 'fill-imgmask'))
            words = [w for w in page.get_text('text', clip=region).split() if w not in set(cap['text'].split())]
            if img / area > 0.5 and len(words) < 5:
                pix = page.get_pixmap(clip=fitz.Rect(region), dpi=200)
                yield page.number, cap['text'], Image.open(io.BytesIO(pix.tobytes('png'))).convert('RGB')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--corpus', default='public_complete,dones_complete')
    ap.add_argument('--dirs', default='', help='PDF folders relative to the repo, instead of --corpus')
    ap.add_argument('--out', default=str(OUT))
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--device', default='cpu')
    a = ap.parse_args()
    from transformers import AutoProcessor, Florence2ForConditionalGeneration
    torch.set_num_threads(a.threads)
    out = Path(a.out)
    proc = AutoProcessor.from_pretrained(MODEL)
    model = Florence2ForConditionalGeneration.from_pretrained(MODEL, torch_dtype=torch.float32).to(a.device).eval()
    done = set()
    if out.exists():
        done = {(r['pdf'], r['page'], r['caption'][:80]) for r in map(json.loads, open(out, encoding='utf-8'))}
    n = 0
    folders = [(d, ROOT / d) for d in a.dirs.split(',')] if a.dirs else [(n, ROOT / 'data/eval_corpus' / n / 'clean') for n in a.corpus.split(',')]
    with open(out, 'a', encoding='utf-8') as f:
        for name, folder in folders:
            for pdf in sorted(folder.rglob('*.pdf')):
                try:
                    figs = list(raster_figures(pdf))
                except Exception as e:
                    print('skip', pdf.name, e, flush=True)
                    continue
                for pno, cap, im in figs:
                    key = (str(pdf.relative_to(ROOT)), pno, cap[:80])
                    if key in done:
                        continue
                    t = time.time()
                    row = dict(pdf=key[0], corpus=name, page=pno, caption=cap, size=im.size)
                    for task in ('<OCR_WITH_REGION>', '<MORE_DETAILED_CAPTION>'):
                        x = proc(text=task, images=im, return_tensors='pt').to(a.device)
                        with torch.no_grad():
                            ids = model.generate(**x, max_new_tokens=256, num_beams=3, do_sample=False)
                        txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
                        res = proc.post_process_generation(txt, task=task, image_size=im.size)[task]
                        row[task.strip('<>').lower()] = res['labels'] if isinstance(res, dict) else res
                    row['secs'] = round(time.time() - t, 1)
                    f.write(json.dumps(row, ensure_ascii=False) + '\n')
                    f.flush()
                    n += 1
                    print(f'{n} {pdf.name} p{pno} {row["secs"]}s', flush=True)
                    if a.limit and n >= a.limit:
                        return
    print('FLORENCE_DONE', n, flush=True)


if __name__ == '__main__':
    main()
