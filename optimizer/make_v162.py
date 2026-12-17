"""v162 = v161 + refill: a locked context may take up to TITLE_LOCK_CAP passages of the named paper.

v161 keeps the named paper's v156 passages (at most MAX_CONTEXT_PAPERS = 24) and drops the other papers, which
leaves locked contexts at 2.6-3.7k words of a 9,000-token budget. v162 searches the named paper again with the
higher cap (same queries, same search as v156's named-paper probe) and appends the new passages after the
reranked ones, so the freed budget goes to the named paper. Unlocked questions are unchanged.

    python optimizer/make_v162.py
    python optimizer/make_v162.py --check
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v161_titlelock_noprune_candidate'
DST = ROOT / 'dist/submission_v162_titlelock_refill_candidate'

LOCK_OLD = '''                    TITLE_LOCKED.add(question)
                    candidates = locked
'''
LOCK_NEW = '''                    TITLE_LOCKED.add(question)
                    candidates = locked
                    paper_cap = TITLE_LOCK_CAP
                    try:  # v162: refill the freed budget from the named paper
                        from source_identity import catalogue
                        have = {(h.get("source", ""), int(h["id"])) for h in candidates}
                        for db in (corpus, knowledge):
                            ids = [p["id"] for p in catalogue(db) if p.get("source") in named]
                            if not ids:
                                continue
                            for query in queries:
                                for h in db.search(query, k=TITLE_LOCK_CAP * 2, max_per_paper=TITLE_LOCK_CAP, paper_ids=ids):
                                    key = (h.get("source", ""), int(h["id"]))
                                    if key not in have and h.get("source") in named:
                                        have.add(key)
                                        candidates.append(h)
                    except Exception as e:
                        print(f"[rag] title lock refill skipped: {e!r}")
'''
CAP_ANCHOR = '''    if TITLE_LOCK and len(named) == 1 and candidates:
'''
CAP_NEW = '''    paper_cap = MAX_CONTEXT_PAPERS
    if TITLE_LOCK and len(named) == 1 and candidates:
'''
TAKE_OLD = 'if cid in seen or per_paper.get(source, 0) >= MAX_CONTEXT_PAPERS or not hit["text"].strip():'
TAKE_NEW = 'if cid in seen or per_paper.get(source, 0) >= paper_cap or not hit["text"].strip():'
FLAG_ANCHOR = 'TITLE_LOCKED = set()'
FLAG_NEW = 'TITLE_LOCK_CAP = 48  # v162: passages a locked context may take from the named paper\nTITLE_LOCKED = set()'
CHANGELOG = '''# v162 change log
v162 = {src} + refill. A locked context (one named paper, AI question) may take up to 48 passages of that paper
instead of 24: the named paper is searched again with the higher cap and the new passages follow the reranked ones,
within the same 9,000-token budget. Unlocked questions are unchanged.

'''


def patch(text):
    for a in (LOCK_OLD, CAP_ANCHOR, TAKE_OLD, FLAG_ANCHOR):
        assert text.count(a) == 1, f'anchor not found exactly once: {a[:50]!r}'
    return (text.replace(FLAG_ANCHOR, FLAG_NEW).replace(CAP_ANCHOR, CAP_NEW)
            .replace(LOCK_OLD, LOCK_NEW).replace(TAKE_OLD, TAKE_NEW))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        new = (DST / 'main.py').read_text(encoding='utf-8')
        assert new == patch((SRC / 'main.py').read_text(encoding='utf-8')), 'main.py differs from the patch'
        print('v162 main.py = v161 main.py + refill')
        return
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    m = DST / 'main.py'
    m.write_text(patch(m.read_text(encoding='utf-8')), encoding='utf-8')
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG.format(src=SRC.name) + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print(f'built {DST}')


if __name__ == '__main__':
    main()
