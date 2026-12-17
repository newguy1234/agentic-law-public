"""v150 = v143 + multi-part answers for AI-paper questions that ask why, how something is obtained, or for a list.
For these the 150-word limit and the stop sentence are replaced by "give each distinct reason, step or item the
source states ... under 250 words". Facility questions are exactly as in v143.

This is v145's gate without its facility branch: v148 showed live that fuller facility answers change nothing
(69.52 = v143), and the AI branch has never been scored live. One change, one domain.

    python optimizer/make_v150.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD = '        return kind == "how" if _facility(question) else kind in ("why", "how", "list")\n'
NEW = '        return False if _facility(question) else kind in ("why", "how", "list")  # v150: AI-paper questions only\n'
CHANGELOG = '''# v150 change log

v150 = v143 + multi-part answers (under 250 words) for AI-paper why/how/list questions (only `main.py` differs from v143).

'''


def main():
    src, dst = ROOT / 'dist/submission_v145_v143_multipart_candidate', ROOT / 'dist/submission_v150_v143_aimultipart_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD) == 1
    p.write_text(m.replace(OLD, NEW), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    text = c.read_text(encoding='utf-8-sig')
    i = text.find('# v145 change log')
    if i >= 0:
        j = text.find('\n# ', i + 1)
        text = text[:i] + (text[j + 1:] if j >= 0 else '')
    c.write_text(CHANGELOG + text, encoding='utf-8')


if __name__ == '__main__':
    main()
