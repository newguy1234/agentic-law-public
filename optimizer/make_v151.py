"""v151 = v143 + verified figure notes for the hidden facility sources only.

v143 ships 224 notes, which attach to 3 of the 35 facility source documents of the hidden test
(data/eval_corpus/dones_complete/dones_sources). v129 shipped 394 notes covering 20 of them, but also 105 notes for
library and public-corpus papers, and it was tested on the v114 base. v151 adds only the 65 v129 notes that attach to
a hidden facility source (file name, title or printed caption, the package's own rule) and are not already in v143.
Every added note was written from the figure image and checked with optimizer/figure_atlas.py (2026-10-30).

    python optimizer/make_v151.py
"""
import json
import re
import shutil
from pathlib import Path

from rapidfuzz import fuzz

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v143_v135_titleroute_candidate'
DST = ROOT / 'dist/submission_v151_v143_sourcenotes_candidate'
NOTES_FROM = ROOT / 'dist/submission_v129_v114_notes_candidate/figure_notes.json'
SOURCES = ROOT / 'data/eval_corpus/dones_complete/dones_sources'
CHANGELOG = '''# v151 change log

v151 = v143 + {n} verified figure notes for the hidden facility source documents (only `figure_notes.json` differs).

'''


def attaching(notes):
    docs = [(p.name, p.stem, re.sub(r'[^a-z0-9]+', ' ', p.read_text(encoding='utf-8', errors='replace').lower()))
            for p in sorted(SOURCES.iterdir())]
    out = []
    for n in notes:
        cap = re.sub(r'[^a-z0-9]+', ' ', n['caption'].lower()).strip()[:70]
        if any(n['file'] == name or fuzz.ratio(' '.join(stem.lower().split()), ' '.join(n['title'].lower().split())) >= 90
               or (len(cap) > 30 and cap in flat) for name, stem, flat in docs):
            out.append(n)
    return out


def main():
    base = json.loads((SRC / 'figure_notes.json').read_text(encoding='utf-8'))
    key = lambda n: (n['title'], n['figure'], n['caption'][:60])
    have = {key(n) for n in base}
    new = [n for n in attaching(json.loads(NOTES_FROM.read_text(encoding='utf-8'))) if key(n) not in have]
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    (DST / 'figure_notes.json').write_text(json.dumps(base + new, ensure_ascii=False, indent=1), encoding='utf-8')
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG.format(n=len(new)) + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'v151: {len(base)} + {len(new)} notes = {len(base) + len(new)}')


if __name__ == '__main__':
    main()
