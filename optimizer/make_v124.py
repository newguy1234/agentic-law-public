"""v124 = v121 + RM3-style pseudo-relevance feedback in the dense/BM25 fusion (overnight sweep winner S3:
top 10 BM25 passages, 10 expansion terms, weight 0.5). Query-side only: the BM25 index and scorer are untouched;
any error in the feedback step falls back to the plain v121 BM25 scores."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'optimizer'))
from search_sweep import HOOK  # noqa: E402

SRC = ROOT / 'dist/submission_v121_intents_candidate'
OUT = ROOT / 'dist/submission_v124_prf_candidate'

hook = (HOOK.replace('PRF_DOCS, PRF_TERMS, PRF_WEIGHT = 0, 0, 0.5  # sweep hook: pseudo-relevance feedback (0 = off)',
                     'PRF_DOCS, PRF_TERMS, PRF_WEIGHT = 10, 10, 0.5  # RM3-style pseudo-relevance feedback (0 = off)')
        .replace('BM25_W = 1.0  # sweep hook: weight of the BM25 rank in the fusion (1.0 = original)\n', '')
        .replace('PSEUDO, PSEUDO_W = {}, 0.0  # sweep hook: Query2doc pseudo passage per question, BM25 weight (0 = off)\n', '')
        .replace("""    if PSEUDO_W and PSEUDO.get(query):
        ptoks = [t for t in dict.fromkeys(_tokens(PSEUDO[query])) if t not in _QUERY_STOPWORDS]
        s = s + PSEUDO_W * bm25.get_scores(ptoks)
""", '')
        .replace('def _bm25_query_scores(bm25, query):', 'def _prf_scores(bm25, query):'))
hook += '''

def _bm25_query_scores(bm25, query):
    try:
        return _prf_scores(bm25, query)
    except Exception as e:
        print(f"[rag] PRF failed, plain BM25: {e!r}")
        return bm25.get_scores(_query_tokens(query))
'''
assert 'PSEUDO' not in hook and 'BM25_W' not in hook and '10, 10, 0.5' in hook

if OUT.exists():
    shutil.rmtree(OUT)
shutil.copytree(SRC, OUT, ignore=shutil.ignore_patterns('__pycache__'))
p = OUT / 'paperdb.py'
s = p.read_text(encoding='utf-8-sig')
old = 'rrf[np.argsort(-bm25.get_scores(_query_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))'
assert s.count(old) == 1 and s.count('\nclass SparseBM25:') == 1
s = s.replace(old, 'rrf[np.argsort(-_bm25_query_scores(bm25, query))] += 1 / (60 + np.arange(1, len(ids) + 1))')
s = s.replace('\nclass SparseBM25:', hook + '\n\nclass SparseBM25:', 1)
p.write_bytes(s.encode('utf-8'))
subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(OUT)], check=True)
