"""Rebuild rows of tables that PyMuPDF's find_tables() misses (borderless tables, ~45% of captioned tables in the
public corpus). Plain text extraction keeps such values one cell per line ("Beam Loss Monitors / 0.005 / 0.104"),
losing which value belongs to which row. Here the words below a "Table N." caption, in the caption's column, are
grouped by baseline into rows and split into cells at wide horizontal gaps. Model-free, PyMuPDF only.

    passages = document_table_rows(doc, skip_pages={pages where find_tables() found a table})
"""
import re

_CAPTION = re.compile(r'^(TABLE|Table)\s+([IVX]+|\d+)\s*[.:|]')
_STOP = re.compile(r'^(Fig(ure)?\.?\s*\d|TABLE\s|Table\s+([IVX]+|\d+)\s*[.:|])')


def _rows(words, y_tol=2.5):
    rows = []
    for w in sorted(words, key=lambda w: ((w[1] + w[3]) / 2, w[0])):
        yc = (w[1] + w[3]) / 2
        if rows and abs(rows[-1][0] - yc) <= y_tol:
            rows[-1][1].append(w)
        else:
            rows.append([yc, [w]])
    return [sorted(ws, key=lambda w: w[0]) for _, ws in rows]


def _cells(row, gap=7.0):
    cells, cur = [], [row[0]]
    for prev, w in zip(row, row[1:]):
        if w[0] - prev[2] > gap:
            cells.append(cur)
            cur = []
        cur.append(w)
    cells.append(cur)
    return [' '.join(w[4] for w in c) for c in cells]


def page_table_rows(page, max_rows=40):
    words = page.get_text('words')
    if not words:
        return []
    width = page.rect.width
    lines = {}
    for w in words:
        lines.setdefault((w[5], w[6]), []).append(w)
    out = []
    for key, ws in sorted(lines.items(), key=lambda kv: (min(w[1] for w in kv[1]), min(w[0] for w in kv[1]))):
        ws = sorted(ws, key=lambda w: w[0])
        text = ' '.join(w[4] for w in ws)
        if not _CAPTION.match(text):
            continue
        x0, x1 = min(w[0] for w in ws), max(w[2] for w in ws)
        if x1 < width * 0.55:
            lo, hi = 0, width * 0.52
        elif x0 > width * 0.45:
            lo, hi = width * 0.48, width
        else:
            lo, hi = 0, width
        # caption block (may wrap over several lines) ends where the block ends
        block = [w for w in words if w[5] == key[0]]
        cap_bottom = max(w[3] for w in block)
        caption = ' '.join(w[4] for w in sorted(block, key=lambda w: (w[6], w[7])))
        below = [w for w in words if w[1] >= cap_bottom - 0.5 and lo <= (w[0] + w[2]) / 2 <= hi and w[5] != key[0]]
        rows = []
        for row in _rows(below):
            cells = _cells(row)
            line = ' '.join(cells)
            if rows and (_STOP.match(line) or (len(cells) == 1 and len(line.split()) >= 9)
                         or max(len(c.split()) for c in cells) >= 7):
                break  # back to prose, or the next figure/table
            if len(cells) == 1 and len(line) <= 4 and line.isalpha() and line.islower():
                continue  # line-end fragments of the neighbouring column ("in", "of", "to")
            rows.append(cells)
            if len(rows) >= max_rows:
                break
        # a table has several multi-cell rows; prose directly under a caption does not
        if sum(len(c) >= 2 for c in rows) < 2:
            continue
        body = '\n'.join(' | '.join(c) for c in rows)
        out.append(f"{caption}\n{body}")
    return out


def document_table_rows(doc, skip_pages=(), max_tables=40):
    out = []
    for page_no, page in enumerate(doc, 1):
        if page_no in skip_pages:
            continue
        try:
            for t in page_table_rows(page):
                out.append(f"Table on page {page_no} (rows rebuilt from layout): {t}")
                if len(out) >= max_tables:
                    return out
        except Exception:
            continue
    return out


if __name__ == '__main__':
    import sys
    import pymupdf
    with pymupdf.open(sys.argv[1]) as d:
        skip = {i for i, p in enumerate(d, 1) if p.find_tables().tables}
        for t in document_table_rows(d, skip):
            print(t[:1500], '\n---')
