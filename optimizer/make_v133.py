"""v133 = v114 (best live, 68.10) + anti-rambling sentence in the system prompt (v131's sentence, without v129's notes).
Only system_prompt.txt differs. Exact local A/B vs v114 (strict judge, same contexts): AI dev scidqa60 0.567 -> 0.700
(+11/-3), samples DONES 0.7 =, AI 0.467 -> 0.533 (+2/-1), DONES dev 0.733 -> 0.689 (+1/-3; the three losses are known
flippers: 403 keeps the same 60 K/rev/mA answer, 114465 and 235 also flipped in the p15/v132 A/Bs). Net +7/130,
answers 10-18% shorter."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v114_stopwords_candidate'
OUT = ROOT / 'dist/submission_v133_v114_norambling_candidate'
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
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
