"""v145 = v143 + multi-part answers for a gated set of questions: AI-paper questions that ask why, how something is
obtained, or for a list, and facility questions that ask how something is obtained. For these the 150-word limit is
replaced by an instruction to give every distinct point the source states, under 250 words, and the stop sentence is
not added. All other questions get v143's prompt unchanged.

Motivation: on the public samples v135 answers 4 of 11 questions whose reference has 150 words or more, against 11 of
14 of the others (results/CHANGE_LEDGER.md, 2026-11-12).

    python optimizer/make_v145.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = '''MULTIPART = True  # gated questions: every distinct point, under 250 words, no stop sentence (v145)
_MULTIPART_SENTENCE = ('The full answer to this question has several parts: give each distinct reason, step or item '
                       'the source states, one sentence each, with its specific values and terms. '
                       'Keep the answer under 250 words.')


def _multipart(question: str) -> bool:
    try:
        from answer_intent import intent
        kind = intent(question)
        return kind == "how" if _facility(question) else kind in ("why", "how", "list")
    except Exception as e:
        print(f"[answer] multipart gate skipped: {e!r}")
        return False


ROUTED_STOP = True'''
OLD_STOP = ('        if ROUTED_STOP and not _facility(question) and _STOP_ANCHOR in system:\n'
            '            system = system.replace(_STOP_ANCHOR, _STOP_SENTENCE + _STOP_ANCHOR, 1)\n')
NEW_STOP = ('        if MULTIPART and _STOP_ANCHOR in system and _multipart(question):\n'
            '            system = system.replace(_STOP_ANCHOR, _MULTIPART_SENTENCE, 1)\n'
            '        elif ROUTED_STOP and not _facility(question) and _STOP_ANCHOR in system:\n'
            '            system = system.replace(_STOP_ANCHOR, _STOP_SENTENCE + _STOP_ANCHOR, 1)\n')
CHANGELOG = '''# v145 change log

v145 = v143 + multi-part answers for gated questions (only `main.py` differs).

'''


def main():
    src, dst = ROOT / 'dist/submission_v143_v135_titleroute_candidate', ROOT / 'dist/submission_v145_v143_multipart_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_FLAG) == 1 and m.count(OLD_STOP) == 1
    p.write_text(m.replace(OLD_FLAG, NEW_FLAG).replace(OLD_STOP, NEW_STOP), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
