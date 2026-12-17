"""v144 = v143 + display-only exponents (v138's change, never uploaded on its own): the final context gets exponents
back where the two neighbouring words match the PDF page; retrieval and passage choice are untouched. Built as v138
plus v143's title-safe routing patch, so only these two changes separate it from v135.

    python optimizer/make_v144.py
"""
import shutil
from pathlib import Path

import make_v143 as v143

ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = '''# v144 change log

v144 = v143 + display-only exponents (v138). Against v135: `main.py` (title-safe routing, exponent display) and
`exponent_table.py`. The exponent worker imports PyMuPDF as `pymupdf` (as the rest of the package), falling back to
the old `fitz` name.

'''


def main():
    src, dst = ROOT / 'dist/submission_v138_v135_displayexp_candidate', ROOT / 'dist/submission_v144_v143_displayexp_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(v143.OLD_GATE) == 1 and m.count(v143.OLD_STOP) == 1 and m.count(v143.OLD_FLAG) == 1
    p.write_text(m.replace(v143.OLD_GATE, v143.NEW_GATE).replace(v143.OLD_STOP, v143.NEW_STOP)
                 .replace(v143.OLD_FLAG, v143.NEW_FLAG), encoding='utf-8')
    # the rest of the package imports PyMuPDF as `pymupdf`; the worker used the deprecated name only
    e = dst / 'exponent_table.py'
    t = e.read_text(encoding='utf-8')
    old = '    import fitz\n'
    new = '    try:\n        import pymupdf as fitz\n    except ImportError:\n        import fitz\n'
    assert t.count(old) == 1
    e.write_text(t.replace(old, new), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
