"""v106 = v93_base + the v101 "derive" sentence, but ONLY for questions classified as computations
(answer_intent.intent == 'compute'). Every other question gets a byte-identical prompt to v93_base, so its greedy answer
is unchanged and the A/B on it is exact.

Why: v101 added the sentence to every question; it fixed sample_09 (building volume from its dimensions) but changed
all answers and cost sample_01 (conceptual) -- live 58.57 vs v84 60.48. The fix that helped is a computation fix, so
apply it only to computations.

    python optimizer/make_v106.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DERIVE = ("If the asked quantity is not stated but follows from values in the context (for example a total from its "
          "parts, a ratio, or a physical quantity from its defining formula), compute it and give the result. ")
ANCHOR = 'For calculations, show the key equation and units.'

OLD = '''        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS
'''
NEW = '''        system, cap = LEAN_PROMPT, MAX_NEW_TOKENS
        if DERIVE_FOR_COMPUTE:
            try:  # computation questions only: derive an unstated quantity from the context's values
                from answer_intent import intent
                if intent(question) == "compute" and _DERIVE_ANCHOR in system:
                    system = system.replace(_DERIVE_ANCHOR, _DERIVE_SENTENCE + _DERIVE_ANCHOR, 1)
            except Exception as e:
                print(f"[answer] derive gate skipped: {e!r}")
'''


def main():
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / 'dist/submission_v106_derivegated_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    assert ANCHOR in (dst / 'system_prompt.txt').read_text(encoding='utf-8-sig')
    p = dst / 'main.py'
    s = p.read_text(encoding='utf-8-sig')
    assert s.count(OLD) == 1
    s = s.replace(OLD, NEW)
    anchor = 'FIGURE_NOTES = True  # verified pre-written figure descriptions (figure_notes.json)'
    s = s.replace(anchor, anchor + '\nDERIVE_FOR_COMPUTE = True  # v106: derive sentence for computation questions only'
                  f'\n_DERIVE_SENTENCE = {DERIVE!r}\n_DERIVE_ANCHOR = {ANCHOR!r}')
    p.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
