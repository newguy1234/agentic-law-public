"""v160 = v156 + strict title lock for AI-paper questions.

When the question names exactly one paper (source_identity.match_sources: arXiv id, quoted or full title, or a
branded alias) and is not a facility question, the context is built from that paper's passages only. Today (v156)
the named paper is sorted first and passages from other papers fill the rest of the budget (a fifth to a third of
AI contexts on dev). A lock needs at least TITLE_LOCK_MIN ranked passages from the named paper, otherwise the
v156 context is kept. Several or no named papers: unchanged. Any error: unchanged.

    python optimizer/make_v160.py
    python optimizer/make_v160.py --check
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v156_v153_tableskip_candidate'
DST = ROOT / 'dist/submission_v160_titlelock_candidate'

OLD = '''    if named and candidates:
        candidates.sort(key=lambda h: (h.get("source") not in named,))
'''
NEW = '''    if named and candidates:
        candidates.sort(key=lambda h: (h.get("source") not in named,))
    if TITLE_LOCK and len(named) == 1 and candidates:
        try:  # v160: one named paper, AI question -> context from that paper only
            if not _facility(question):
                locked = [h for h in candidates if h.get("source") in named]
                if len(locked) >= TITLE_LOCK_MIN:
                    TITLE_LOCK_LOG.append((question[:80], next(iter(named)), len(candidates) - len(locked)))
                    candidates = locked
        except Exception as e:
            print(f"[rag] title lock skipped: {e!r}")
'''
FLAG_ANCHOR = 'IDENTITY_MATCH = True\n'
FLAG_NEW = '''IDENTITY_MATCH = True
TITLE_LOCK = True  # v160: a question naming exactly one paper reads only that paper (AI questions)
TITLE_LOCK_MIN = 3  # fewer ranked passages from the named paper: keep the v156 context
TITLE_LOCK_LOG = []  # (question, source, passages dropped) for local checks
'''
CHANGELOG = '''# v160 change log
v160 = {src} + strict title lock. An AI-paper question that names exactly one paper (arXiv id, title or branded
name, as matched by source_identity.match_sources) gets its context from that paper only; v156 put the named
paper first and filled the remaining budget with other papers' passages. Facility questions, questions naming
no paper or several papers, and named papers with fewer than 3 ranked passages keep the v156 context.

'''


def patch(text):
    assert text.count(OLD) == 1 and text.count(FLAG_ANCHOR) == 1, 'anchors not found exactly once'
    return text.replace(FLAG_ANCHOR, FLAG_NEW).replace(OLD, NEW)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        new = (DST / 'main.py').read_text(encoding='utf-8')
        assert new == patch((SRC / 'main.py').read_text(encoding='utf-8')), 'main.py differs from the patch'
        print('v160 main.py = v156 main.py + title lock')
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
