"""Build an isolated candidate: remove explicit paper-title prefix from reranker query only.

Source matching/search still receive the original question. The reranker then scores
the information need rather than repeated title words. This is an unverified ablation.
"""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v106_derivegated_candidate'
DST = ROOT / 'results/v106_overnight_20261019/focus_rerank_candidate'


def main():
    if DST.exists():
        raise FileExistsError(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'reranker.py'
    s = p.read_text(encoding='utf-8')
    s = s.replace('import json\n', 'import json\nimport re\n')
    old = '    return _model.predict([(query, t[:1500]) for t in texts], batch_size=32, show_progress_bar=False)'
    assert s.count(old) == 1
    new = '''    # Explicit title prefixes are handled by identity matching upstream.
    focused = re.sub(r"^\\s*In the paper '[^']{8,240}',\\s*", "", query, flags=re.I)
    if len(focused.split()) >= 5:
        query = focused
    return _model.predict([(query, t[:1500]) for t in texts], batch_size=32, show_progress_bar=False)'''
    p.write_text(s.replace(old, new), encoding='utf-8')
    print(DST)


if __name__ == '__main__':
    main()
