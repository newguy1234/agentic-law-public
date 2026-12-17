"""Can Florence-2's reading of raster figures add anything a dev answer needs? Generation-free upper bound.

For each dev question, take the reference answer's content words. A word counts as "only in images" when no PDF of
the question's corpus has it in its text layer but Florence-2 read it (OCR labels; its detailed captions invent content, e.g. a benchmark bar chart described as
cancer diagnoses, so they are not used) from a figure
of that corpus. Zero such words on a dev set means image reading cannot change that set's contexts for the better.

    python optimizer/lora/cnn/florence_gain.py
"""
import json
import re
from pathlib import Path

import fitz

ROOT = Path(__file__).resolve().parents[3]
E = ROOT / 'results/evaluator_v2_20261014'
F = ROOT / 'results/lora/figure'
SETS = {'samples25': 'data/eval_corpus/public_complete', 'dones': 'data/eval_corpus/dones_complete',
        'spiqaB60': 'data/benchmarks/qasa/pdfs'}
STOP = set('the and for with that this are was were from have has been their they which what when where how why '
           'not but can also into than then such these those its other more most used using use paper authors '
           'author based between each both does there about over only some will would could should may'.split())
tok = lambda s: set(re.findall(r'[a-z0-9][a-z0-9\-\.]*[a-z0-9]', s.lower()))


def main():
    rows = [json.loads(l) for f in ('florence.jsonl', 'florence_spiqa.jsonl') if (F / f).exists()
            for l in open(F / f, encoding='utf-8')]
    print(f'{len(rows)} figures read by Florence-2')
    out = {}
    for name, corpus in SETS.items():
        text = set()
        for p in (ROOT / corpus).rglob('*.pdf'):
            try:
                text |= tok(' '.join(pg.get_text() for pg in fitz.open(p)))
            except Exception:
                pass
        figs = [r for r in rows if r['pdf'].replace('\\', '/').startswith(corpus)]
        img = set()
        for r in figs:
            img |= tok(' '.join(r.get('ocr_with_region') or []))  # OCR only: the detailed captions hallucinate
        only_img = img - text
        qs = json.loads((E / f'dev_{name}.json').read_text(encoding='utf-8'))
        hits = []
        for q in qs:
            need = {w for w in tok(q['reference']) - tok(q['question']) if w not in STOP and len(w) > 2}
            new = sorted(need & only_img)
            if new:
                hits.append(dict(id=q['id'], words=new, missing_from_text=sorted(need - text)))
        out[name] = dict(figures=len(figs), words_only_in_images=len(only_img), questions=len(qs), hits=hits)
        print(f'{name}: {len(figs)} figures, {len(only_img)} words only in images; '
              f'{len(hits)}/{len(qs)} questions whose reference uses one: {[(h["id"], h["words"]) for h in hits]}')
    (F / 'florence_gain.json').write_text(json.dumps(out, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
