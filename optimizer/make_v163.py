"""v163 = v162 with a smaller refill: a locked context may take up to 36 named-paper passages (v162: 48).

    python optimizer/make_v163.py
    python optimizer/make_v163.py --check
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'dist/submission_v162_titlelock_refill_candidate'
DST = ROOT / 'dist/submission_v163_titlelock_refill36_candidate'
OLD = 'TITLE_LOCK_CAP = 48  # v162: passages a locked context may take from the named paper'
NEW = 'TITLE_LOCK_CAP = 36  # v163: passages a locked context may take from the named paper (v162: 48)'


def patch(text):
    assert text.count(OLD) == 1
    return text.replace(OLD, NEW)


if __name__ == '__main__':
    if '--check' in sys.argv:
        assert (DST / 'main.py').read_text(encoding='utf-8') == patch((SRC / 'main.py').read_text(encoding='utf-8'))
        print('v163 main.py = v162 main.py with cap 36')
    else:
        if DST.exists():
            shutil.rmtree(DST)
        shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('__pycache__'))
        (DST / 'main.py').write_text(patch((DST / 'main.py').read_text(encoding='utf-8')), encoding='utf-8')
        c = DST / 'CHANGELOG.md'
        c.write_text('# v163 change log\nv163 = v162 with the title-lock refill capped at 36 named-paper passages (v162: 48).\n\n'
                     + c.read_text(encoding='utf-8-sig'), encoding='utf-8')
        print(f'built {DST}')
