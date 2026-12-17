"""v130 = v129 + lossless table speed-up: find_tables is skipped on pages with no vector drawings. PyMuPDF's default
"lines" strategy builds tables from ruling lines, so such pages cannot yield a table: 0 tables on 1480 such pages of the
223 DONES PDFs (saves 79 s of 398 s find_tables time; the drawing count costs 23 s) and identical output on 225/225
public PDFs. Unlike v125, pages with many paths are NOT skipped (that dropped 8 tables), so parsed text and tables, and
therefore every context and answer, are byte-identical to v129."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v129_v114_notes_candidate'
OUT = ROOT / 'dist/submission_v130_tables_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))

p = OUT / 'main.py'
s = p.read_bytes().decode('utf-8')
nl = '\r\n' if '\r\n' in s else '\n'
old = '        if GATE_TABLES and not mentions:' + nl + '            continue' + nl
assert s.count(old) == 1, 'table gate anchor'
s = s.replace(old, old + (
    '        try:  # v130: no vector drawings -> no ruling lines -> find_tables cannot find a table (lossless skip)' + nl +
    '            if not page.get_cdrawings():' + nl +
    '                continue' + nl +
    '        except Exception:' + nl +
    '            pass' + nl))
p.write_bytes(s.encode('utf-8'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
