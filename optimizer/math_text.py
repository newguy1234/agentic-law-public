"""Math-preserving PDF text: keep powers of ten, unit exponents and subscripts that plain text extraction flattens.

Plain `page.get_text()` turns "2.4 x 10^10" into "2.4 x 1010", "7x10^-9" into "7x10-9" and "cm^-2 s^-1" into
"cm-2 s-1", so the answer model reads wrong magnitudes. Here every text line is rebuilt from its spans: a span set
in a smaller font than the line's main text and raised above its baseline (or flagged superscript by the PDF) is
written as ^x, or ^(...) when longer than one token; a smaller, lowered span is written as _x. The Unicode minus becomes
"-". Everything else is identical to the plain text. Needs only PyMuPDF.

    python optimizer/math_text.py explain <pdf> [--max 40]   # every change on each page, before -> after
    python optimizer/math_text.py stats <pdf-or-folder>       # how many exponents/subscripts were restored, timing
"""
import re
import sys

_SUPER_FLAG = 1  # PyMuPDF span flag bit for superscript

try:
    import pymupdf as _pm
    _FLAGS = _pm.TEXTFLAGS_TEXT  # same character handling as page.get_text()
except Exception:
    _FLAGS = None


_EXP = re.compile(r'^[-+\u2212]?\d{1,3}(?:\.\d+)?$')
_UNITS = {'m', 'cm', 'mm', 'km', 'nm', 'um', '\u00b5m', '\u03bcm', 's', 'ms', 'h', 'd', 'y', 'g', 'kg', 'mg', 'l', 'L', 'mL',
          'W', 'kW', 'MW', 'GW', 'J', 'kJ', 'MJ', 'eV', 'keV', 'MeV', 'GeV', 'TeV', 'Bq', 'MBq', 'GBq', 'TBq', 'Sv', 'mSv',
          '\u00b5Sv', '\u03bcSv', 'Gy', 'kGy', 'MGy', 'Pa', 'kPa', 'MPa', 'GPa', 'K', 'A', 'mA', 'V', 'kV', 'MV', 'T', 'Hz',
          'MHz', 'GHz', 'n', 'p', 'sr', 'mol', 'dpa', 'fpy', 'yr', 'min', 'b', 'mb', 'barn', 'C', '\u00b5C', '\u03bcC'}
_POW10 = re.compile(r'(?:^|[^\d.])10$')


def _script(text, mark):
    t = text.strip().replace('\u2212', '-')
    return f'{mark}{t}' if re.fullmatch(r'[-+]?[\w.]{1,4}', t) else f'{mark}({t})'


def _is_exponent(prev, text):
    """A raised number is mathematical when it follows a power of ten ('10') or a unit symbol ('cm', 'MeV');
    after an ordinary word it is an affiliation or footnote marker and is left as it was."""
    t = text.strip()
    if not _EXP.match(t):
        return False
    p = prev.rstrip()
    if _POW10.search(p):
        return True
    if not p:
        return False
    token = re.split(r'[\s(/\u00b7.\-\u00d7*]', p)[-1]
    if p.endswith(')') or re.fullmatch(r'[a-zA-Z\u0370-\u03ff]', token):
        return re.fullmatch(r'[-+\u2212]?\d', t) is not None  # x^2, sigma^2, (a+b)^2
    if token not in _UNITS:
        return False  # an ordinary word ('of', a surname): footnote, affiliation or isotope marker, left as it was
    return t[0] in '-+\u2212' or len(t) == 1


def _is_subscript(prev, text):
    t = text.strip()
    return bool(prev.rstrip()[-1:].isalpha() and re.fullmatch(r'[\w/.,+-]{1,6}', t)) and any(c.isdigit() for c in t) \
        or bool(prev.rstrip()[-1:].isalpha() and re.fullmatch(r'[a-zA-Z]{1,3}', t) and len(prev.rstrip()) <= 3)


def page_text(page):
    """Plain-text equivalent of page.get_text() with ^ and _ restored, plus the number of restored scripts."""
    out_lines, restored = [], 0
    for block in page.get_text('dict', flags=_FLAGS)['blocks']:
        if block.get('type') != 0:
            continue
        for line in block['lines']:
            spans = [s for s in line['spans'] if s['text']]
            if not spans:
                continue
            main = max(spans, key=lambda s: len(s['text'].strip()) * s['size'])
            size, base = main['size'], main['origin'][1]
            parts = []
            for s in spans:
                text = s['text']
                small = s['size'] < 0.85 * size
                dy = s['origin'][1] - base
                prev = ''.join(parts)
                raised = s['flags'] & _SUPER_FLAG or (small and dy < -0.15 * size)
                if s is not main and text.strip() and raised and _is_exponent(prev, text):
                    text = _script(text, '^')
                    restored += 1
                elif s is not main and text.strip() and small and dy > 0.1 * size and _is_subscript(prev, text):
                    text = _script(text, '_')
                    restored += 1
                parts.append(text)
            out_lines.append(''.join(parts).replace('−', '-'))
    return '\n'.join(out_lines) + '\n', restored


def document_text(doc):
    texts, restored = [], 0
    for page in doc:
        try:
            t, n = page_text(page)
        except Exception:
            t, n = page.get_text(), 0
        texts.append(t)
        restored += n
    return texts, restored


def _changes(plain, fixed, limit):
    import difflib
    a, b = plain.split(), fixed.split()
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != 'equal':
            ctx = ' '.join(a[max(0, i1 - 4):i1])
            out.append(f"...{ctx} [{' '.join(a[i1:i2])}] -> [{' '.join(b[j1:j2])}]")
            if len(out) >= limit:
                break
    return out


def main():
    import time
    from pathlib import Path
    import pymupdf
    cmd, target = sys.argv[1], Path(sys.argv[2])
    limit = int(sys.argv[sys.argv.index('--max') + 1]) if '--max' in sys.argv else 40
    files = sorted(target.rglob('*.pdf')) if target.is_dir() else [target]
    total, pages, t0 = 0, 0, time.time()
    for f in files:
        with pymupdf.open(f) as doc:
            if cmd == 'explain':
                shown = 0
                for page in doc:
                    fixed, n = page_text(page)
                    if n:
                        for c in _changes(page.get_text().replace('−', '-'), fixed, limit - shown):
                            print(f'p{page.number + 1}: {c}')
                            shown += 1
                    if shown >= limit:
                        break
            else:
                _, n = document_text(doc)
                total += n
                pages += len(doc)
    if cmd == 'stats':
        print(f'{len(files)} PDFs, {pages} pages, {total} scripts restored, {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
