"""Read a paper the way a reviewer would: one Markdown digest per PDF plus cropped figure images, so Claude (or a
person) can read text, tables, figures and their explanations side by side.

Output in results/reader/<slug>/:
  digest.md      title, section outline (from font sizes), abstract, every figure with its caption, the text printed
                 in it and the sentences that discuss it, every table (detected grid, or rows rebuilt from layout),
                 and display equations;
  fig_<n>.png    crop of each figure body (150 dpi) -> open with an image viewer / Claude's Read tool;
  page_<n>.png   with --pages, full page renders for anything the crops miss.

    python optimizer/paper_reader.py <pdf> [--pages 3,7] [--out results/reader]
"""
import argparse
import re
import sys
from pathlib import Path

import pymupdf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from figure_index import _CAPTION, _blocks, _citing_sentences, _graphic_rects, _region, _sentences_citing  # noqa: E402
from table_rows import page_table_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
_EQ = re.compile(r'[=≈≤≥∝∑∫]')


def _slug(path):
    return re.sub(r'[^A-Za-z0-9]+', '_', Path(path).stem)[:60].strip('_')


def outline(doc):
    """Headings: lines in a font clearly larger than body text, or bold short numbered lines."""
    sizes = {}
    for page in doc:
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines', []):
                for s in line['spans']:
                    sizes[round(s['size'], 1)] = sizes.get(round(s['size'], 1), 0) + len(s['text'])
    body = max(sizes, key=sizes.get) if sizes else 10
    out = []
    for pno, page in enumerate(doc, 1):
        for b in page.get_text('dict')['blocks']:
            for line in b.get('lines', []):
                text = ' '.join(''.join(s['text'] for s in line['spans']).split())
                if not 3 <= len(text) <= 90 or not line['spans']:
                    continue
                s = line['spans'][0]
                bold = 'bold' in s['font'].lower() or s['flags'] & 16
                numbered = re.match(r'^(\d+(\.\d+)*\.?|[IVX]+\.)\s+[A-Z]', text)
                if s['size'] >= body + 1.5 or (bold and numbered):
                    out.append((pno, text))
    return out


def abstract(text):
    m = re.search(r'(?is)\babstract\b[\s.:—-]*(.{200,2500}?)(?:\n\s*(?:1\.?\s+)?introduction\b|\n\s*keywords|\n\s*index terms)', text)
    return ' '.join(m.group(1).split()) if m else ' '.join(text[:1500].split())


def read(pdf, out_root, pages=()):
    doc = pymupdf.open(pdf)
    out = Path(out_root) / _slug(pdf)
    out.mkdir(parents=True, exist_ok=True)
    pages_text = [p.get_text() for p in doc]
    full = '\n'.join(pages_text)
    cites = _citing_sentences(' '.join(full.split()))
    title = (doc.metadata or {}).get('title') or Path(pdf).stem
    lines = [f'# {title}', '', f'Source: `{pdf}` — {len(doc)} pages', '', '## Abstract', '', abstract(full), '', '## Outline', '']
    lines += [f'- p{p}: {t}' for p, t in outline(doc)[:80]]
    figs, tables, eqs = [], [], []
    for pno, page in enumerate(doc, 1):
        blocks = _blocks(page)
        rects = None
        for b in blocks:
            m = _CAPTION.match(b['text'])
            if not m or re.match(r'^Fig(?:ure)?\.?\s*[\d.\-]+\s+(?:shows|illustrates|presents|depicts|gives|displays|is|are|compares|summari[sz]es)\b',
                                 b['text']):
                continue  # prose that cites the figure ("Figure 18 shows ..."), not its caption
            rects = rects if rects is not None else _graphic_rects(page)
            region = _region(b['bbox'], rects, page.rect)
            label = m.group(2)
            img = ''
            inside = ''
            if region and (region[2] - region[0]) > 40 and (region[3] - region[1]) > 30:
                clip = pymupdf.Rect(region) + (-4, -4, 4, 4)
                name = f'fig_{label.replace(".", "_")}_p{pno}.png'
                page.get_pixmap(dpi=150, clip=clip).save(out / name)
                img = name
                inside = ' '.join(page.get_text('text', clip=clip).split())[:600]
            figs.append((label, pno, b['text'], inside, _sentences_citing(cites, label), img))
        try:
            found = page.find_tables().tables
        except Exception:
            found = []
        for t in found:
            md = t.to_markdown().strip().replace('<br>', ' ')
            if md.count('|') >= 6:
                tables.append((pno, 'detected grid', md))
        if not found:
            for t in page_table_rows(page):
                tables.append((pno, 'rows rebuilt from layout', t))
        for b in blocks:
            t = b['text']
            if _EQ.search(t) and len(t) < 160 and (len(re.findall(r'[A-Za-z]{4,}', t)) <= 4 or re.search(r'\(\d+\)\s*$', t)):
                eqs.append((pno, t))
    lines += ['', f'## Figures ({len(figs)})', '']
    for label, pno, cap, inside, disc, img in figs:
        lines += [f'### Figure {label} (page {pno})', '', f'**Caption:** {cap}', '']
        if img:
            lines += [f'![Figure {label}]({img})', '']
        if inside:
            lines += [f'**Text inside the figure:** {inside}', '']
        for s in disc:
            lines += [f'- discussed: {s}']
        lines += ['']
    lines += [f'## Tables ({len(tables)})', '']
    for pno, how, t in tables:
        lines += [f'### Page {pno} ({how})', '', t, '']
    lines += [f'## Display equations ({len(eqs)})', ''] + [f'- p{p}: `{t}`' for p, t in eqs[:60]]
    for p in pages:
        doc[p - 1].get_pixmap(dpi=130).save(out / f'page_{p}.png')
    (out / 'digest.md').write_text('\n'.join(lines), encoding='utf-8')
    return out / 'digest.md', len(figs), len(tables)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pdf', nargs='+')
    ap.add_argument('--pages', default='')
    ap.add_argument('--out', default=str(ROOT / 'results/reader'))
    args = ap.parse_args()
    pages = [int(x) for x in args.pages.split(',') if x.strip()]
    for pdf in args.pdf:
        path, nf, nt = read(pdf, args.out, pages)
        print(f'{path}  figures {nf}  tables {nt}')


if __name__ == '__main__':
    main()
