"""v95 = v93_base + full-paper context for questions that name a corpus paper.

Why: AI questions (35 of 50 live) name their paper; SciDQA showed 15/27 wrong answers had the reference facts in the
named paper but not in the selected chunks. Instead of ~25 retrieved chunks, the model reads the named paper in
document order (overlaps trimmed): whole if it fits FULL_PAPER_TOKENS, else its most relevant chunks (cross-encoder)
kept in document order; the best other passages fill up to FULL_CONTEXT_TOKENS. Pruning is skipped for these
questions (it would cut the paper). Questions that name no paper are unchanged.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD = '''                take(neighbor)

    return selected
'''
NEW = '''                take(neighbor)

    if FULL_PAPER and named:
        try:
            full = _full_paper_hits(question, corpus, named, tokenizer)
            if full:
                keys = {(h.get("source", ""), int(h["id"])) for h in full}
                cost = lambda h: len(tokenizer(h["text"], add_special_tokens=False)["input_ids"])
                used_full = sum(cost(h) for h in full)
                others = []
                for h in selected:
                    if (h.get("source", ""), int(h["id"])) in keys or h.get("source") in named:
                        continue
                    c = cost(h)
                    if used_full + c > FULL_CONTEXT_TOKENS:
                        continue
                    used_full += c
                    others.append(h)
                _FULL_PAPER_QUESTIONS.add(question)
                print(f"[rag] full paper: {len(full)} passages of the named paper + {len(others)} others, {used_full} tokens")
                return full + others
        except Exception as e:
            print(f"[rag] full-paper context skipped: {e!r}")

    return selected
'''

HELPER = '''

_FULL_PAPER_QUESTIONS = set()


def _full_paper_hits(question, db, named, tokenizer):
    """All passages of the (first) named corpus paper in document order with chunk overlaps trimmed; if longer than
    FULL_PAPER_TOKENS, its most relevant passages (cross-encoder), still in document order."""
    from source_identity import catalogue
    papers = [p for p in catalogue(db) if p.get("source") in named]
    if not papers:
        return []
    pid = papers[0]["id"]
    rows = db.conn.execute("SELECT id FROM chunks WHERE paper_id=? ORDER BY position", (pid,)).fetchall()
    hits, prev = [], None
    for (cid,) in rows:
        h = db.get_chunk(int(cid))
        if not h or not h.get("text", "").strip():
            continue
        if prev is not None and h.get("kind") == "text" and prev.get("kind") == "text":
            h["text"] = _trim_overlap(h["text"], prev["text"], True)
        hits.append(h)
        prev = h
    cost = [len(tokenizer(h["text"], add_special_tokens=False)["input_ids"]) for h in hits]
    if sum(cost) <= FULL_PAPER_TOKENS:
        return hits
    from reranker import rerank_texts
    scores = [float(s) for s in rerank_texts(question, [(str(h.get("title") or "") + ". " + h["text"])[:1500] for h in hits], DEVICE)]
    keep, used = set(), 0
    for i in sorted(range(len(hits)), key=lambda i: -scores[i]):
        if used + cost[i] <= FULL_PAPER_TOKENS:
            keep.add(i)
            used += cost[i]
    return [hits[i] for i in sorted(keep)]
'''


def main():
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / 'dist/submission_v95_fullpaper_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    assert s.count(OLD) == 1
    s = s.replace(OLD, NEW)
    s = s.replace('\n\ndef _select_context_hits(', HELPER + '\n\ndef _select_context_hits(', 1)
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nFULL_PAPER = True  # questions naming a corpus paper read that paper in order'
                  '\nFULL_PAPER_TOKENS = 12000  # named paper share'
                  '\nFULL_CONTEXT_TOKENS = 14000  # total context for full-paper questions')
    # no pruning for full-paper questions (it would cut the paper)
    old = '    context = _prune_context(question, context)\n'
    assert s.count(old) == 1, 'prune call'
    s = s.replace(old, '    if question not in _FULL_PAPER_QUESTIONS:\n        context = _prune_context(question, context)\n')
    # the formatted context must not be truncated below the full-paper size
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
