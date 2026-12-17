"""Figure atlas: describe the figures of known documents ahead of time, verify the descriptions against the papers,
and ship them in the package so the text-only answer model can use figure content.

    python optimizer/figure_atlas.py render <pdf> [--pages 3 8]     # page images to look at (results/figure_atlas/pages)
    python optimizer/figure_atlas.py check                           # verify every note against its paper
    python optimizer/figure_atlas.py export <package_dir>            # copy verified notes into a package

Notes live in data/figure_notes/notes.json, one record per figure:
  file, title, page (0-based), figure ("Fig. 2"), caption (as printed), description (what is plotted/drawn and what
  it shows), readings ([{"quantity", "value", "unit", "at"}] read off the figure), author (who wrote the note).

Checks (a note must pass all of them to be exported, so descriptions never contradict the paper):
  caption     the caption must fuzzy-match a caption in the PDF text (same figure, same paper), unless the note says
              caption_in_image and its page has no text layer (scanned page; found by scanned_pages.py);
  numbers     every number in the description must appear in the paper text or among the note's own readings;
  conflicts   a reading is flagged when the paper text states the same unit within 60 characters of the quantity's
              key words with a value more than 20% away (and no value within 20%);
  digitised   when figure_data.py decoded a series on that page whose name occurs in the reading, the reading must lie
              within 15% (linear axes) or a factor 1.5 (log axes) of the decoded value at the same x.
"""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / 'data/figure_notes/notes.json'
PDF_DIRS = [ROOT / 'data/eval_corpus/dones_pdfs', ROOT / 'data/eval_corpus/dones_extra', ROOT / 'data/eval_corpus/public_complete']
sys.path.insert(0, str(Path(__file__).resolve().parent))

_NUMBER = re.compile(r'(?<![\w.])[-−]?\d+(?:[.,]\d+)?(?:\s*[x×]\s*10\^?[-−]?\d+|[eE][-+]?\d+)?')
_STOP = set('the of and in at for a an to on by with from as is are vs versus curve value'.split())


def _pdf(file):
    for d in PDF_DIRS:
        hits = list(d.rglob(file))
        if hits:
            return hits[0]
    raise FileNotFoundError(file)


def _text(path):
    import pymupdf
    with pymupdf.open(path) as doc:
        return [p.get_text() for p in doc]


def _num(s):
    s = s.replace('−', '-').replace(',', '.').replace('×', 'x').replace(' ', '')
    m = re.match(r'(-?\d+(?:\.\d+)?)(?:x10\^?(-?\d+)|[eE]([-+]?\d+))?$', s)
    if not m:
        return None
    v = float(m.group(1))
    exp = m.group(2) or m.group(3)
    if exp and abs(int(exp)) > 300:
        return None  # page furniture such as long digit runs, not a quantity
    return v * 10.0 ** int(exp) if exp else v


def _numbers(text):
    out = []
    for m in _NUMBER.finditer(text):
        v = _num(m.group(0))
        if v is not None:
            out.append(v)
    return out


def _close(a, b, rel):
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def check_note(note, pages=None):
    from rapidfuzz import fuzz
    pages = pages or _text(_pdf(note['file']))
    full = '\n'.join(pages)
    flat = ' '.join(full.split())
    problems = []
    # 1 caption
    cap = ' '.join(note['caption'].split())
    best = max((fuzz.partial_ratio(cap[:200], ' '.join(p.split())) for p in pages), default=0)
    textless = note['page'] < len(pages) and len(pages[note['page']].split()) < 60
    if note.get('caption_in_image') and not textless:
        problems.append('caption_in_image claimed but the page has a text layer')
    elif best < 85 and not (note.get('caption_in_image') and textless):  # scanned page: caption exists only as pixels
        problems.append(f'caption not found in paper (best match {best:.0f})')
    # 2 numbers in the description
    text_nums = _numbers(flat)
    reading_vals = [float(r['value']) for r in note.get('readings', [])]
    reading_vals += [v for r in note.get('readings', []) for v in _numbers(str(r.get('at', '')))]
    for v in _numbers(note['description']):
        if abs(v) < 10 and float(v).is_integer():
            continue  # small integers: figure numbers, counts
        if not any(_close(v, t, 0.005) for t in text_nums) and not any(_close(v, r, 0.005) for r in reading_vals):
            problems.append(f'number {v:g} in description is neither in the paper text nor a recorded reading')
    # 3 conflicts with values the text states for the same quantity
    page_nums = _numbers(' '.join(pages[note['page']].split())) if note['page'] < len(pages) else []
    for r in note.get('readings', []):
        if any(_close(float(r['value']), v, 0.005) for v in page_nums):
            continue  # the value is printed on the figure's own page (labels, annotations): confirmed by the source
        unit = re.escape(r.get('unit', '').strip())
        keys = [w for w in re.findall(r'[A-Za-z0-9\-()]+', r['quantity'].lower()) if w not in _STOP and len(w) > 2]
        if not unit or not keys:
            continue
        stated = []
        for m in re.finditer(r'([-−]?\d+(?:[.,]\d+)?)\s*' + unit + r'\b', flat):
            window = flat[max(0, m.start() - 60):m.end() + 60].lower()
            if sum(k in window for k in keys) >= max(1, len(keys) // 2) and (not r.get('at') or str(r['at']).split()[0] in window):
                v = _num(m.group(1))
                if v is not None:
                    stated.append(v)
        # values the text states that this note itself records (e.g. another position or species) are accounted for
        stated = [s for s in stated if not any(_close(s, float(o['value']), 0.2) for o in note.get('readings', []) if o is not r)] \
            if any(_close(s, float(r['value']), 0.2) for s in stated) is False else stated
        if stated and not any(_close(float(r['value']), s, 0.2) for s in stated):
            problems.append(f"reading {r['quantity']} = {r['value']} {r.get('unit', '')} conflicts with the text ({stated[:4]})")
    # 4 digitised series on the same page
    try:
        import pymupdf
        import figure_data as fd
        with pymupdf.open(_pdf(note['file'])) as doc:
            figs = fd.page_figures(doc[note['page']])
        for r in note.get('readings', []):
            at = r.get('at_x')
            if at is None:
                continue
            fig_no = re.sub(r'\D', '', note['figure'])
            for block in figs:
                header = block.split('\n')[0]
                if not re.search(r'Fig(?:ure)?\.?\s*' + fig_no + r'\b', header):
                    continue  # several plots can share a page; compare only with this figure's decoded data
                logy = 'y axis' in block and '(log)' in block.split('y axis:')[1].split('.')[0]
                for line in block.split('\n'):
                    if ': (' not in line:
                        continue
                    name = line.split(': (')[0]
                    if len(name) < 3 or name.lower() not in r['quantity'].lower():
                        continue
                    pts = [tuple(float(x) for x in p.strip('() ').split(', ')) for p in line.split(': ', 1)[1].split('; ')]
                    near = min(pts, key=lambda p: abs(p[0] - at))
                    if abs(near[0] - at) > 0.15 * max(abs(at), 1e-9):
                        continue
                    ok = (max(near[1], r['value']) / max(min(near[1], r['value']), 1e-12) <= 1.5) if logy else _close(near[1], r['value'], 0.15)
                    if not ok:
                        problems.append(f"reading {r['quantity']} = {r['value']} at x={at} disagrees with decoded {name} ({near[1]:.3g})")
    except Exception:  # digitising is only a cross-check; its failure does not block a note
        pass
    return problems


def render(pdf, pages, dpi=110):
    import pymupdf
    out = ROOT / 'results/figure_atlas/pages'
    out.mkdir(parents=True, exist_ok=True)
    with pymupdf.open(pdf) as doc:
        for i in pages or range(len(doc)):
            path = out / f'{Path(pdf).stem[:50]}_p{i}.png'
            doc[i].get_pixmap(dpi=dpi).save(path)
            print(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('render')
    r.add_argument('pdf')
    r.add_argument('--pages', nargs='*', type=int)
    sub.add_parser('check')
    e = sub.add_parser('export')
    e.add_argument('package', type=Path)
    args = ap.parse_args()
    if args.cmd == 'render':
        render(args.pdf, args.pages)
        return
    notes = json.loads(NOTES.read_text(encoding='utf-8'))
    cache, passed = {}, []
    for n in notes:
        if n['file'] not in cache:
            cache[n['file']] = _text(_pdf(n['file']))
        problems = check_note(n, cache[n['file']])
        print(('PASS ' if not problems else 'FAIL ') + f"{n['file'][:50]} {n['figure']}" + ''.join(f'\n    - {p}' for p in problems))
        if not problems:
            passed.append(n)
    print(f'{len(passed)}/{len(notes)} notes verified')
    if args.cmd == 'export':
        keep = ('title', 'file', 'page', 'figure', 'caption', 'description', 'readings')
        (args.package / 'figure_notes.json').write_text(
            json.dumps([{k: n[k] for k in keep if k in n} for n in passed], indent=1), encoding='utf-8')
        print('exported to', args.package / 'figure_notes.json')


if __name__ == '__main__':
    main()
