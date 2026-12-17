"""v161 = v160's title lock without pruning the named paper.

v160 (strict title lock) lost on dev (105 vs v156 109 of 145): the lock kept all 24 selected passages of the named
paper, but v156's CONTEXT_PRUNE = 0.3 then dropped the 30% least relevant passages. With other papers in the
context those are mostly other papers' passages; in a locked context they are the named paper's own (24 -> 17,
contexts about half of v156). v161 locks as v160 and skips the pruning for locked questions, so the context is
exactly v156's named-paper selection with the other papers removed. Everything else is v156.

    python optimizer/make_v161.py
    python optimizer/make_v161.py --check
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v161_titlelock_noprune_candidate'

OLD = '''    if named and candidates:
        candidates.sort(key=lambda h: (h.get("source") not in named,))
'''
NEW = '''    if named and candidates:
        candidates.sort(key=lambda h: (h.get("source") not in named,))
    if TITLE_LOCK and len(named) == 1 and candidates:
        try:  # v161: one named paper, AI question -> context from that paper only, not pruned
            if not _facility(question):
                locked = [h for h in candidates if h.get("source") in named]
                if len(locked) >= TITLE_LOCK_MIN:
                    TITLE_LOCK_LOG.append((question[:80], next(iter(named)), len(candidates) - len(locked)))
                    TITLE_LOCKED.add(question)
                    candidates = locked
        except Exception as e:
            print(f"[rag] title lock skipped: {e!r}")
'''
PRUNE_OLD = '''    context = _prune_context(question, context)
'''
PRUNE_NEW = '''    if question not in TITLE_LOCKED:  # v161: a locked context holds only the named paper; keep all of it
        context = _prune_context(question, context)
'''
FLAG_ANCHOR = 'IDENTITY_MATCH = True\n'
FLAG_NEW = '''IDENTITY_MATCH = True
TITLE_LOCK = True  # v161: a question naming exactly one paper reads only that paper (AI questions)
TITLE_LOCK_MIN = 3  # fewer ranked passages from the named paper: keep the v156 context
TITLE_LOCK_LOG = []  # (question, source, passages dropped) for local checks
TITLE_LOCKED = set()  # search questions whose context was locked: their context is not pruned
'''
CHANGELOG = '''# v161 change log
v161 = {src} + title lock without pruning. An AI-paper question that names exactly one paper (arXiv id, title or
branded name, as matched by source_identity.match_sources) gets its context from that paper only, and that context
is not pruned (v156 drops the 30% least relevant passages; in a one-paper context those would be the paper's own).
The named paper keeps exactly the passages v156 selects for it. Facility questions, questions naming no paper or
several papers, and named papers with fewer than 3 ranked passages keep the v156 context.

'''


def patch(text):
    for a in (OLD, PRUNE_OLD, FLAG_ANCHOR):
        assert text.count(a) == 1, f'anchor not found exactly once: {a[:40]!r}'
    return text.replace(FLAG_ANCHOR, FLAG_NEW).replace(OLD, NEW).replace(PRUNE_OLD, PRUNE_NEW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        new = (DST / 'main.py').read_text(encoding='utf-8')
        assert new == patch((SRC / 'main.py').read_text(encoding='utf-8')), 'main.py differs from the patch'
        print('v161 main.py = v156 main.py + title lock without pruning')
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
