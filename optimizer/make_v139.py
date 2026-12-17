"""v139 = v138 + quote then answer for facility questions only (_LIBRARY_DOMAIN); AI questions keep v138's prompts.
One extra short generation per facility question, skipped after SECOND_PASS_UNTIL seconds of the run or on any failure.

    python optimizer/make_v139.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_USER = '''        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _lean_user(question, evidence)},
        ]
        try:
            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))
'''
NEW_USER = '''        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": _lean_user(question, evidence)},
        ]
        if (SECOND_PASS and index == 0 and evidence and _LIBRARY_DOMAIN.search(question)
                and (_RUN_START is None or time.time() - _RUN_START < SECOND_PASS_UNTIL)):
            try:  # facility questions: copy the key sentences first, then answer with them placed last
                quotes = _generate_plain(tokenizer, model, [
                    {"role": "system", "content": _QUOTE_SYSTEM},
                    {"role": "user", "content": f"Context:\\n{evidence}\\n\\nQuestion: {question}"}], 300)
                if quotes.strip():
                    messages[1]["content"] += (f"\\n\\nPassages that bear most directly on it:\\n{quotes}"
                                               f"\\n\\nQuestion (answer this): {question}")
            except Exception as e:
                print(f"[answer] second pass skipped: {e!r}")
        try:
            text = _generate_plain(tokenizer, model, messages, cap if index == 0 else min(512, cap))
'''
OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = '''SECOND_PASS = True  # quote then answer for _LIBRARY_DOMAIN questions (v139)
SECOND_PASS_UNTIL = 2700.0  # seconds of the run after which facility questions go back to one generation
_QUOTE_SYSTEM = ('Copy, word for word, the two to four sentences of the context that bear most directly on the question. '
                 'Output only those sentences, one per line. If some are only loosely related, copy them anyway.')
ROUTED_STOP = True'''
CHANGELOG = '''# v139 change log

v139 = v138 + quote then answer for facility questions only (only `main.py` differs).

## 2026-11-02: v139

- Questions matching `_LIBRARY_DOMAIN` get one short extra generation that copies the key context sentences; these are
  placed after the context, before the question is repeated. AI-paper questions keep v138's prompts.
- Skipped after 2,700 s of the run or on any failure, which gives v138's prompt.

'''


def main():
    src, dst = ROOT / 'dist/submission_v138_v135_displayexp_candidate', ROOT / 'dist/submission_v139_v138_quotefirst_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_USER) == 1 and m.count(OLD_FLAG) == 1
    p.write_text(m.replace(OLD_USER, NEW_USER).replace(OLD_FLAG, NEW_FLAG), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
