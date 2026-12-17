"""v154 = v153 + relevance-edges passage order for AI-paper questions ("lost in the middle", Liu et al. 2024).

Reading the failing public AI answers (sample_11): the passages that hold the reference's argument were retrieved
(reranker ranks 6 and 9 of 129 in the named paper) but sat in the middle of a 4,000-word context, because v143 puts
a paper's passages in source order. The model answered from the opening passages with a generic paraphrase.
v154 orders AI-question contexts by relevance with the best passage first and the second best last (the existing,
never-shipped CONTEXT_ORDER = "edges" code path). Same passages, same pruning; facility questions keep source order.

    python optimizer/make_v154.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v153_v143_algorithms_candidate'
DST = ROOT / 'dist/submission_v154_v153_aiedges_candidate'
EDITS = [
    ('''    if CONTEXT_ORDER == "source":
        # Keep the document groups in relevance order, but restore source order within each paper.''',
     '''    order = CONTEXT_ORDER
    if AI_CONTEXT_ORDER:
        try:  # v154: AI-paper questions get relevance-edges order; facility questions keep CONTEXT_ORDER
            if not _facility(question):
                order = AI_CONTEXT_ORDER
        except Exception as e:
            print(f"[rag] context order gate skipped: {e!r}")
    if order == "source":
        # Keep the document groups in relevance order, but restore source order within each paper.'''),
    ('''    elif CONTEXT_ORDER == "edges" and len(selected) > 2:''', '''    elif order == "edges" and len(selected) > 2:'''),
    ('''CONTEXT_ORDER = 'source'  # edges or source (source order within ranked papers)\n''',
     '''CONTEXT_ORDER = 'source'  # edges or source (source order within ranked papers)
AI_CONTEXT_ORDER = 'edges'  # v154: order for non-facility questions (best passage first, second best last)
'''),
]
CHANGELOG = '''# v154 change log

v154 = v153 + AI-paper contexts in relevance-edges order (best passage first, second best last); facility questions
unchanged (only `main.py` differs from v153).

'''


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    p = DST / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    for old, new in EDITS:
        assert s.count(old) == 1, old[:70]
        s = s.replace(old, new)
    compile(s, 'main.py', 'exec')
    p.write_text(s, encoding='utf-8')
    c = DST / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
    print('built', DST.name)


if __name__ == '__main__':
    main()
