"""v132 = v114 (best live, 68.10) + question-template words removed from BM25 QUERY tokens: the same mechanism as
v114's live-proven change (query side only; index and scorer untouched). Removed: the phrase "in the context of" and the
words specific/specifically/regarding/described/describe/describes/considering/according/mentioned/discussed/terms.
"paper" is kept (dropping it reshuffled 55/60 named-paper AI contexts, search_sweep S15). Generation-free coverage vs
v114 (search_sweep S17): samples 0.606 -> 0.610 (3/25 contexts changed), DONES dev 0.606 -> 0.605 (16/45 changed, 92%
passage overlap), scidqa 0.520 = (2/60 changed), spiqa 0.684 = (3/60 changed). Only paperdb.py differs."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v114_stopwords_candidate'
OUT = ROOT / 'dist/submission_v132_template_stopwords_candidate'
if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))
p = OUT / 'paperdb.py'
s = p.read_bytes().decode('utf-8')
nl = '\r\n' if '\r\n' in s else '\n'
old = ('def _query_tokens(query: str) -> list[str]:' + nl +
       '    toks = _tokens(query)' + nl +
       '    kept = [t for t in dict.fromkeys(toks) if t not in _QUERY_STOPWORDS]' + nl)
assert s.count(old) == 1, 'query tokens anchor'
new = ('# v132: question-template words (DONES questions start "In the context of IFMIF-DONES, ..."); "paper" is kept' + nl +
       '_TEMPLATE_WORDS = frozenset("specific specifically regarding described describe describes considering according "' + nl +
       '                            "mentioned discussed terms".split())' + nl +
       '_IN_CONTEXT_OF = re.compile(r"\\bin the context of\\b", re.I)' + nl + nl + nl +
       'def _query_tokens(query: str) -> list[str]:' + nl +
       '    toks = _tokens(query)' + nl +
       '    try:' + nl +
       '        stripped = _tokens(_IN_CONTEXT_OF.sub(" ", query))' + nl +
       '        kept = [t for t in dict.fromkeys(stripped) if t not in _QUERY_STOPWORDS and t not in _TEMPLATE_WORDS]' + nl +
       '    except Exception:' + nl +
       '        kept = [t for t in dict.fromkeys(toks) if t not in _QUERY_STOPWORDS]' + nl)
s = s.replace(old, new, 1)
assert '\nimport re' in s or s.startswith('import re') or 'import re\r\n' in s, 'paperdb must import re'
p.write_bytes(s.encode('utf-8'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
