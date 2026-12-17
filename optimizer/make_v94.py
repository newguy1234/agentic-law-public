"""v94 = v93_base + evidence-sufficiency re-retrieval (Corrective-RAG-lite, no new model).

Evaluator: the bundled cross-encoder's mean score of the three most relevant selected passages. On v84/v93_base
answers (samples + DONES dev), contexts behind retrieval failures have a median top-3 mean of -0.02 vs 2.92 for
correct answers; a threshold of 0 catches 10/18 retrieval failures and fires on 10/96 correct ones.
Action when it fires: one more search with different views (the question's rule-based sub-queries), over the corpus
AND the bundled library, plus a deeper search inside the named paper; new passages that the cross-encoder scores
above the current top-3 mean are added into the reserve between the retrieval budget (9k) and the context limit (10k).
Nothing already selected is removed.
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

    if EVIDENCE_CHECK and RERANK and selected:
        try:
            from reranker import rerank_texts
            sc = sorted((float(x) for x in rerank_texts(
                question, [(str(h.get("title") or "") + ". " + h["text"])[:1500] for h in selected], DEVICE)), reverse=True)
            top3 = sum(sc[:3]) / max(1, len(sc[:3]))
            if top3 < EVIDENCE_TOP3:
                views = [question] + [v for v in _intent_queries(question, limit=4) if v != question]
                extra = _multiquery_hits(corpus, views, 40, MAX_CONTEXT_PAPERS) + _multiquery_hits(knowledge, views, 20, 4)
                if named:
                    extra += _identity_restricted_hits(question, corpus, views, 60, named)
                    extra += _identity_restricted_hits(question, knowledge, views, 30, named)
                fresh, keys = [], set()
                for h in extra:
                    key = (h.get("source", ""), int(h["id"]))
                    if key not in seen and key not in keys and h.get("text", "").strip():
                        keys.add(key)
                        fresh.append(h)
                if fresh:
                    fs = [float(x) for x in rerank_texts(
                        question, [(str(h.get("title") or "") + ". " + h["text"])[:1500] for h in fresh], DEVICE)]
                    better = [h for s, h in sorted(zip(fs, fresh), key=lambda t: -t[0]) if s > top3][:8]
                    budget = MAX_CONTEXT_TOKENS  # the reserve between the retrieval budget and the context limit
                    added = sum(1 for h in better if take(h))
                    print(f"[rag] evidence check: top-3 relevance {top3:.2f} < {EVIDENCE_TOP3}; "
                          f"{len(fresh)} new candidates, {added} added")
        except Exception as e:
            print(f"[rag] evidence check skipped: {e!r}")

    return selected
'''


def main():
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / 'dist/submission_v94_evidence_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    assert s.count(OLD) == 1
    s = s.replace(OLD, NEW)
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nEVIDENCE_CHECK = True  # re-retrieve when the best passages score low (cross-encoder)'
                  '\nEVIDENCE_TOP3 = 0.0  # top-3 mean relevance threshold (retrieval failures median -0.02, correct 2.92)')
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
