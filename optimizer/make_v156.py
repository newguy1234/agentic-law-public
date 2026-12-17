"""v156 = v153 + lossless table-detection skip (the v130 change, never shipped on the v135 line).

PyMuPDF's find_tables locates tables from ruling lines and filled rectangles, i.e. vector drawings. A page with no
vector drawings cannot yield a table, so it is skipped without calling find_tables. Answers are unchanged by
construction (identical table passages, checked on every local PDF by optimizer/check_v152_tables.py); only the
indexing time drops, which matters for the leaderboard tie-break (lower inference time).

    python optimizer/make_v156.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v153_v143_algorithms_candidate'
DST = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
OLD = '''        try:
            for t_no, table in enumerate(page.find_tables().tables, 1):
'''
NEW = '''        try:  # v156 (v152 change): no vector drawings -> no ruling lines or cell fills -> find_tables cannot find a table
            if not page.get_cdrawings():
                continue
        except Exception:
            pass
        try:
            for t_no, table in enumerate(page.find_tables().tables, 1):
'''
CHANGELOG = '''# v156 change log

v156 = v153 + find_tables skipped on pages without vector drawings (lossless; only `corpus_files.py` differs).

'''


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'corpus_files.py'
    s = p.read_text(encoding='utf-8-sig')
    assert s.count(OLD) == 1
    p.write_text(s.replace(OLD, NEW), encoding='utf-8')
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print('built', DST.name)


if __name__ == '__main__':
    main()
