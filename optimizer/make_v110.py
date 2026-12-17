"""v110 = v109 (v106 + acronym-safe typo fixer + arithmetic fixes) + isotope-aware BM25 queries.

Borrowed from RaulGhisa's DSQA entry (report 2026-10-19, BM25 v2: +4.2 pts DONES evidence recall): '7Be' in papers,
'Be7'/'Be-7' in questions were different keyword tokens. An isotope token in the QUERY also searches its other
spellings (optimizer/isotope_tokens.variants); documents, vocabulary and IDF are untouched, so any question without an
isotope token gets bit-identical BM25 scores. (A first version renamed document tokens; that shifted the IDF floor
idf.mean() and tie order for every query, and changed sample_09.)
Prompt, model, notes and retrieval settings are unchanged.

    python optimizer/make_v110.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OLD_Q1 = '''        return bm25.get_scores(_tokens(query)) if bm25 else np.zeros(n)
'''
NEW_Q1 = '''        return bm25.get_scores(_query_tokens(query)) if bm25 else np.zeros(n)
'''
OLD_Q2 = '''            rrf[np.argsort(-bm25.get_scores(_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))
'''
NEW_Q2 = '''            rrf[np.argsort(-bm25.get_scores(_query_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))
'''
OLD_T = '''def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text.lower())
'''
NEW_T = OLD_T + '''

def _query_tokens(query: str) -> list[str]:
    """Query tokens plus the other spellings of any isotope token (be7 -> 7be, be-7). Documents, vocabulary and IDF
    are untouched, so a query without an isotope gets exactly the tokens (and scores) it had before."""
    toks = _tokens(query)
    if not ISOTOPE_QUERY:
        return toks
    extra = [v for t in toks for v in _iso_variants(t)]
    return toks + [v for v in dict.fromkeys(extra) if v not in toks]


ISOTOPE_QUERY = True
try:
    from isotope_tokens import variants as _iso_variants
except Exception:  # missing helper: plain query tokens
    ISOTOPE_QUERY = False
'''


def main():
    src, dst = ROOT / 'dist/submission_v109_minimal_robust_candidate', ROOT / 'dist/submission_v110_isotope_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(ROOT / 'optimizer/isotope_tokens.py', dst / 'isotope_tokens.py')
    p = dst / 'paperdb.py'
    s = p.read_text(encoding='utf-8-sig')
    for old, new in ((OLD_T, NEW_T), (OLD_Q1, NEW_Q1), (OLD_Q2, NEW_Q2)):
        assert s.count(old) == 1, old[:40]
        s = s.replace(old, new)
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
