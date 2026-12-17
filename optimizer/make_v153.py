"""v153 = v143 + algorithm (pseudocode) blocks laid out line by line for AI papers.

New capability: PDF text extraction flattens an algorithm box into one run of words, often split across two
passages ("for sampled minibatch {xk}N k=1 do for all k ... end for return encoder ..."). When a retrieved passage
contains part of such a box, v153 opens the PDF, reads the box line by line from its own column (algo_blocks.py:
caption, rules, indentation kept, ends at its return statement) and puts it, labelled, directly before that passage.

Gate and exactness: the block is added only when at least two of the box's own code lines occur in a selected
passage. Every other context is byte-identical to v143: pruning drops the same number of ordinary passages (blocks
are not counted and never pruned) and dedup passes blocks through unchanged. At most two blocks per question.

    python optimizer/make_v153.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v143_v135_titleroute_candidate'
DST = ROOT / 'dist/submission_v153_v143_algorithms_candidate'

EDITS_MAIN = [
    # 1. flag + helper, before _build_context
    ('def _build_context(question: str, corpus_dir: str, tokenizer) -> str:\n',
     '''ALGORITHM_BLOCKS = True  # v153: algorithm boxes of retrieved PDF passages, line by line (algo_blocks.py)
_ALG_CACHE = {}
_ALG_MENTION = re.compile(r"Algorithm\\s*\\d")


def _squash(text: str) -> str:
    return re.sub(r"\\s+", "", text).lower()


def _with_algorithm_blocks(selected: list, corpus_dir: str) -> list:
    """Put the line-by-line layout of an algorithm box before a selected corpus passage that contains part of that
    box (two or more of its code lines, whitespace ignored). Any failure returns the selection unchanged."""
    try:
        out, added, done = [], 0, set()
        for hit in selected:
            source = str(hit.get("source", ""))
            text = hit.get("text") or ""
            if (added < 2 and source.startswith("corpus:") and source.lower().endswith(".pdf")
                    and _ALG_MENTION.search(text)):
                path = Path(corpus_dir) / source[len("corpus:"):]
                if path not in _ALG_CACHE:
                    import pymupdf
                    from algo_blocks import blocks
                    with pymupdf.open(str(path)) as doc:
                        _ALG_CACHE[path] = blocks(doc)
                flat = _squash(text)
                for n, (page, block) in sorted(_ALG_CACHE[path].items()):
                    if (source, n) in done or added >= 2:
                        continue
                    code = [_squash(line) for line in block.split("\\n")[1:]]
                    if sum(1 for c in code if len(c) >= 12 and c in flat) >= 2:
                        out.append({"source": source, "title": hit.get("title", ""), "kind": "text", "id": -n,
                                    "paper_id": hit.get("paper_id"),
                                    "text": f"[Algorithm {n} as laid out on page {page}, one line per step]\\n{block[:2500]}"})
                        done.add((source, n))
                        added += 1
            out.append(hit)
        return out
    except Exception as e:
        print(f"[rag] algorithm blocks skipped: {e!r}")
        return selected


def _build_context(question: str, corpus_dir: str, tokenizer) -> str:
'''),
    # 2. insert blocks after ordering, before formatting
    ('    context = format_hits(selected, max_chars=10_000, label=toolbox.label)\n',
     '''    if ALGORITHM_BLOCKS:
        selected = _with_algorithm_blocks(selected, corpus_dir)
    context = format_hits(selected, max_chars=10_000, label=toolbox.label)
'''),
    # 3. pruning: blocks never pruned and not counted
    ('''        n_drop = int(len(blocks) * CONTEXT_PRUNE)
        # verified figure notes are never pruned: they carry the figure content that raised the hidden score
        candidates = [i for i in range(len(blocks)) if not blocks[i][1].lstrip().startswith("[Figure description")]
''',
     '''        algo = sum(1 for _, b in blocks if b.lstrip().startswith("[Algorithm "))  # v153: not counted, never pruned
        n_drop = int((len(blocks) - algo) * CONTEXT_PRUNE)
        # verified figure notes are never pruned: they carry the figure content that raised the hidden score
        candidates = [i for i in range(len(blocks)) if not blocks[i][1].lstrip().startswith(("[Figure description", "[Algorithm "))]
'''),
]
EDIT_COMPACT = ('''    for head, body in blocks:
        body = _norm(body)
''', '''    for head, body in blocks:
        if body.lstrip().startswith('[Algorithm '):  # v153: line-by-line algorithm layout, kept as it is
            groups.append([head, [body.strip()]])
            continue
        body = _norm(body)
''')
CHANGELOG = '''# v153 change log

v153 = v143 + algorithm (pseudocode) boxes of retrieved PDF passages laid out line by line (`algo_blocks.py`, new;
`main.py` and `context_compact.py` patched). Contexts without such a passage are identical to v143.

'''


def main():
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
    m = DST / 'main.py'
    s = m.read_text(encoding='utf-8-sig')
    for old, new in EDITS_MAIN:
        assert s.count(old) == 1, old[:80]
        s = s.replace(old, new)
    m.write_text(s, encoding='utf-8')
    c = DST / 'context_compact.py'
    t = c.read_text(encoding='utf-8-sig')
    assert t.count(EDIT_COMPACT[0]) == 1
    c.write_text(t.replace(*EDIT_COMPACT), encoding='utf-8')
    shutil.copy2(ROOT / 'optimizer/algo_blocks.py', DST / 'algo_blocks.py')
    ch = DST / 'CHANGELOG.md'
    ch.write_text(CHANGELOG + ch.read_text(encoding='utf-8-sig'), encoding='utf-8')
    compile(s, 'main.py', 'exec')
    print('built', DST.name)


if __name__ == '__main__':
    main()
