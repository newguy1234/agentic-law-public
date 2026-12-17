"""v128 = v125 (v121 + pruned library + table speed-ups) + 48 verified figure notes for seven 2025 IFMIF-DONES Nuclear Fusion special-issue papers
(safety/licensing, test systems, irradiation modules, breeding blanket mock-ups, accelerator systems, logistics, DONES performance),
written from the figure images (results/figure_notes_20261030, optimizer/assemble_notes_20261030.py). Notes attach only
to those documents when they are in the corpus; every other context is unchanged. Figure notes are the change with the
best live record (v73: +3)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v125_lean_library_candidate'
OUT = ROOT / 'dist/submission_v128_lean_notes_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))
notes = json.loads((OUT / 'figure_notes.json').read_text(encoding='utf-8'))
new = json.loads((ROOT / 'results/figure_notes_20261030/notes_new.json').read_text(encoding='utf-8'))
have = {(n['title'], n['figure']) for n in notes}
notes += [n for n in new if (n['title'], n['figure']) not in have]
(OUT / 'figure_notes.json').write_text(json.dumps(notes, ensure_ascii=False, indent=1), encoding='utf-8')
print(len(notes), 'notes')
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
