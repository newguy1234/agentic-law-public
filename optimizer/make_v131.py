"""v131 = v129 + anti-rambling sentence in the system prompt (user request 30 Oct: "remove rambling"). Only
system_prompt.txt differs: answers should stop once the question is answered, without background the question did not
ask for, restated context, or a closing summary. The 150-word limit and MAX_NEW_TOKENS are unchanged (hard caps lost
live: v91)."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v129_v114_notes_candidate'
OUT = ROOT / 'dist/submission_v131_norambling_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))
p = OUT / 'system_prompt.txt'
s = p.read_text(encoding='utf-8')
old = 'Keep the answer under 150 words.'
assert s.count(old) == 1
s = s.replace(old, 'Stop as soon as the question is answered: no background it did not ask for, no restating of the '
                   'context, no closing summary. ' + old)
p.write_text(s, encoding='utf-8')
if '--no-zip' not in sys.argv:
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
