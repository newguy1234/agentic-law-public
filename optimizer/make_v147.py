"""v147 = v145 + the multi-part sentence for every facility question (v145: facility questions asking "how" only).
AI-paper questions are as in v145. Motivation: facility references are long (median 140 words on the local sets,
answers 88), v145's one gated facility question (sample_05) turned correct, and the earlier anti-rambling sentence
lost on DONES dev (v133: +1/-3), i.e. facility answers do better when fuller.

    python optimizer/make_v147.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD = '        return kind == "how" if _facility(question) else kind in ("why", "how", "list")\n'
NEW = '        return True if _facility(question) else kind in ("why", "how", "list")  # v147: all facility questions\n'
CHANGELOG = '''# v147 change log

v147 = v145 + multi-part answers for every facility question (only `main.py` differs from v145).

'''


def main():
    src, dst = ROOT / 'dist/submission_v145_v143_multipart_candidate', ROOT / 'dist/submission_v147_v145_facilityfull_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD) == 1
    p.write_text(m.replace(OLD, NEW), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
