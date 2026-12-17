"""Assemble figure notes written on 30 Oct 2026 (results/figure_notes_20261030/desc_<lib>.json: figure number ->
description written from the figure image) into figure_notes.json entries. Caption and page come from the PDF via the
paper_reader digest; each caption is checked to occur in the PDF text, as main._figure_notes matches on it."""
import json
import re
import sqlite3
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[1]
DESC = ROOT / 'results/figure_notes_20261030'
db = sqlite3.connect(ROOT / 'dist/submission_v121_intents_candidate/papers.db')
norm = lambda s: re.sub(r'[^a-z0-9]+', ' ', s.lower()).strip()
out = []
for f in sorted(DESC.glob('desc_*.json')):
    lib = f.stem.split('_')[1]
    if lib.isdigit():  # library paper: title from papers.db
        title = db.execute('select title from papers where id=?', (int(lib),)).fetchone()[0]
        name = f'lib{lib}'
    else:  # not in the library: title from the digest
        name = f'nf_{lib}'
        title = (ROOT / f'results/reader/dl20261030/{name}/digest.md').read_text(encoding='utf-8').splitlines()[0][2:]
    pdf = ROOT / f'data/manual_pdfs/dl_20261030/{name}.pdf'
    flat = norm(' '.join(p.get_text() for p in pymupdf.open(pdf)))
    digest = (ROOT / f'results/reader/dl20261030/{name}/digest.md').read_text(encoding='utf-8')
    for num, desc in json.loads(f.read_text(encoding='utf-8')).items():
        m = re.search(r'### Figure %s \(page (\d+)\)\s*\n\*\*Caption:\*\* (.*)' % num, digest)
        page, caption = int(m.group(1)) - 1, ' '.join(m.group(2).split())
        assert norm(caption)[:70] in flat, (lib, num)
        out.append(dict(title=title, file=pdf.name, page=page, figure=f'Figure {num}', caption=caption,
                        description=desc))
# gap notes: figures of corpus papers that already had some notes (gap_<name>.json with pdf, digest, title, file)
for f in sorted(DESC.glob('gap_*.json')):
    g = json.loads(f.read_text(encoding='utf-8'))
    flat = norm(' '.join(p.get_text() for p in pymupdf.open(ROOT / g['pdf'])))
    digest = (ROOT / g['digest']).read_text(encoding='utf-8')
    for num, desc in g['notes'].items():
        m = re.search(r'### Figure %s \(page (\d+)\)\s*\n\*\*Caption:\*\* (.*)' % re.escape(num), digest)
        page, caption = int(m.group(1)) - 1, ' '.join(m.group(2).split())
        assert norm(caption)[:70] in flat, (f.name, num)
        label = caption.split(' ')[0] + ' ' + num if caption.startswith('Fig') else f'Figure {num}'
        out.append(dict(title=g['title'], file=g['file'], page=page, figure=label.rstrip('.'), caption=caption,
                        description=desc))
(DESC / 'notes_new.json').write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding='utf-8')
print(len(out), 'notes;', ', '.join(sorted({n['title'][:40] for n in out})))
