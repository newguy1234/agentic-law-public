"""v126 = v125 + a gated "calculation method" note for DONES questions that ask how a quantity is calculated
(public sample_05: the context held the FISPACT-II / MCNP6.2 / McDeLicious method of the DONES status paper, but the
answer mixed in FZK-2005 and STUMM values from other documents). Fires only on DONES/IFMIF/LIPAc/EVEDA questions of the
form "how is/are ... calculated/computed/estimated/...": 1/25 public samples, 0/45 DONES dev, 0/120 AI dev questions,
so every other prompt is byte-identical to v125's."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v125_lean_library_candidate'
OUT = ROOT / 'dist/submission_v126_dones_method_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))

p = OUT / 'main.py'
s = p.read_bytes().decode('utf-8')
nl = '\r\n' if '\r\n' in s else '\n'

anchor = '_DERIVE_SENTENCE = '
assert s.count(anchor) == 1, 'derive anchor'
s = s.replace(anchor, (
    'DONES_METHOD_NOTE = True  # v126: DONES "how is X calculated" questions: the source\'s own method, not a mix' + nl +
    '_DONES_METHOD = re.compile(r"\\bhow (?:is|are|was|were|do|does|did)\\b[^?]{0,120}?\\b(?:calculated|computed|derived|'
    'determined|obtained|estimated|assessed|evaluated|simulated|modell?ed|predicted)\\b", re.I)' + nl +
    '_DONES_METHOD_TEXT = ("This asks how a quantity is calculated: describe the calculation as the most detailed DONES '
    'source in the context gives it (codes, nuclear data, inputs, assumptions and steps), then its results; do not mix '
    'in methods or values from other documents.")' + nl + anchor), 1)

old = '            print(f"[answer] why note skipped: {e!r}")' + nl
assert s.count(old) == 1, 'why-note anchor'
s = s.replace(old, old + (
    '    if DONES_METHOD_NOTE and _DONES_Q.search(question) and _DONES_METHOD.search(question):' + nl +
    '        tail += "\\n\\n" + _DONES_METHOD_TEXT' + nl))
p.write_bytes(s.encode('utf-8'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
