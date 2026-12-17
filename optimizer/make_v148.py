"""v148 = v143 + multi-part answers for facility questions only: every facility question gets "give each distinct
reason, step or item the source states ... under 250 words" in place of the 150-word limit. AI-paper questions are
exactly as in v143 (v145's AI gate is dropped: it was level locally, +2 samples and SPIQA +1 against SciDQA -2, and
earlier AI prompt notes lost live). One change, one domain.

    python optimizer/make_v148.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD = '        return True if _facility(question) else kind in ("why", "how", "list")  # v147: all facility questions\n'
NEW = '        return bool(_facility(question))  # v148: facility questions only\n'
CHANGELOG = '''# v148 change log

v148 = v143 + multi-part answers (under 250 words) for facility questions only (only `main.py` differs from v143).

'''


def main():
    src, dst = ROOT / 'dist/submission_v147_v145_facilityfull_candidate', ROOT / 'dist/submission_v148_v143_facilityfull_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD) == 1
    p.write_text(m.replace(OLD, NEW), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    text = c.read_text(encoding='utf-8-sig')
    for head in ('# v147 change log', '# v145 change log'):  # keep only v148's own entry above v143's log
        i = text.find(head)
        if i >= 0:
            j = text.find('\n# ', i + 1)
            text = text[:i] + (text[j + 1:] if j >= 0 else '')
    c.write_text(CHANGELOG + text, encoding='utf-8')


if __name__ == '__main__':
    main()
