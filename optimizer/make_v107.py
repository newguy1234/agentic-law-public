"""Package the already-patched v107 candidate and align optimizer/arith_check.py.

v107 = v106 + arithmetic postprocessor bugfixes + acronym typo guard + number-anchor prune protection.
The winning v106 ZIP is never modified.

    python optimizer/make_v107.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DST = ROOT / 'dist/submission_v107_robust_candidate'


def main():
    main_py = (DST / 'main.py').read_text(encoding='utf-8-sig')
    typo = (DST / 'typo_fix.py').read_text(encoding='utf-8-sig')
    arith = (DST / 'arith_check.py').read_text(encoding='utf-8-sig')
    assert 'PRUNE_PROTECT_NUMBERS' in main_py, 'main.py missing prune-number protection'
    assert '_question_number_anchors' in main_py, 'main.py missing number-anchor helper'
    assert 'sum(c.isupper()' in typo, 'typo_fix.py missing acronym guard'
    assert 'replacements = []' in arith and 're.split(_OP, chain)' in arith, 'arith_check.py missing v107 fixes'
    shutil.copy2(DST / 'arith_check.py', ROOT / 'optimizer/arith_check.py')
    readme = DST / 'README.md'
    body = readme.read_text(encoding='utf-8-sig')
    note = ('\n\nv107 robustness (relative to competition v106): safer arithmetic postprocessing, '
            'uppercase-acronym typo guard, and prune protection for passages that contain distinctive '
            'numbers from the question. Unverified competition gain.\n')
    if 'v107 robustness' not in body:
        readme.write_text(body.rstrip() + note, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(DST)], check=True)
    print('Packaged', DST.with_suffix('.zip'))


if __name__ == '__main__':
    main()
