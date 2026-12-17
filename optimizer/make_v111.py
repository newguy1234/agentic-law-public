"""v111 = v109 + BM25 stopword-floor fix and query-token dedup (RaulGhisa BM25 v2, report 2026-10-19).
Our SparseBM25 copies rank_bm25: terms in >50% of passages (negative IDF) get a floor weight 0.25 * mean(IDF) instead
of ~0, and repeated query tokens are summed, so long questions accumulate stopword noise. v111 sets negative IDF to 0
and deduplicates query tokens. UNTESTED at answer level (changes every question's keyword ranking).
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EDITS = [
    ('        idf = np.where(idf < 0, epsilon * float(idf.mean()), idf).astype(np.float32)\n',
     '        idf = np.where(idf < 0, 0.0, idf).astype(np.float32)  # v111: no stopword floor (Raul, BM25 v2)\n'),
    ('        cols = [self.vocab[t] for t in query_tokens if t in self.vocab]\n',
     '        cols = [self.vocab[t] for t in dict.fromkeys(query_tokens) if t in self.vocab]  # v111: dedup\n'),
]


def main():
    src, dst = ROOT / 'dist/submission_v109_minimal_robust_candidate', ROOT / 'dist/submission_v111_bm25floor_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'paperdb.py'
    s = p.read_text(encoding='utf-8-sig')
    for old, new in EDITS:
        assert s.count(old) == 1, old
        s = s.replace(old, new)
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
