"""v125 = v121 (no PRF; v124's PRF scored 53.33 live) + pruned bundled library (optimizer/prune_library.py):
generic AI-topic papers and reference/acknowledgement/boilerplate chunks removed. main.py and paperdb.py are v121's."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v121_intents_candidate'
OUT = ROOT / 'dist/submission_v125_lean_library_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__', 'papers.db'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/prune_library.py'), str(SRC / 'papers.db'), str(OUT / 'papers.db')],
               check=True)
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)

# Table extraction speed-ups (find_tables was ~90% of parse time): skip pages with no vector drawings (find_tables'
# default line strategy cannot find a table there; identical output on 225/225 public PDFs) and pages with more than
# MAX_TABLE_DRAWINGS paths (plots / colour maps: one 303k-path page took 43 s and gave only junk "tables").
p = OUT / 'main.py'
s = p.read_bytes().decode('utf-8')
nl = '\r\n' if '\r\n' in s else '\n'
old = '        if GATE_TABLES and not mentions:' + nl + '            continue' + nl
assert s.count(old) == 1, 'table gate anchor'
new = old + ('        try:' + nl +
             '            n_paths = len(page.get_cdrawings())' + nl +
             '        except Exception:' + nl +
             '            n_paths = 1' + nl +
             '        if n_paths == 0 or n_paths > MAX_TABLE_DRAWINGS:  # v125: no ruling lines, or a plot/colour map' + nl +
             '            continue' + nl)
s = s.replace(old, new)
anchor = 'GATE_TABLES = False'
assert s.count(anchor) == 1
s = s.replace(anchor, 'MAX_TABLE_DRAWINGS = 50_000  # v125: find_tables skipped on pages with more vector paths (plots)' + nl + anchor)
p.write_bytes(s.encode('utf-8'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
