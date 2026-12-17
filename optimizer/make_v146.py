"""v146 = v143 + two style examples in the system prompt (demonstration RAG without demonstration documents; Yue et al.,
"Inference scaling for long-context RAG", ICLR 2025). The examples are invented, on topics outside both domains, and
show the form of the public reference answers: the answer itself first, then the source's supporting specifics.
Every question gets them, so every answer may change: this is not a gated change.

    python optimizer/make_v146.py
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = '''STYLE_EXAMPLES = True  # two invented question/answer pairs showing the answer form (v146)
_STYLE_EXAMPLES = (
    "Two examples of the form, from unrelated documents (never reuse their content): "
    "Q: What share of the main coolant flow does the sampling bypass take? "
    "A: About 3% of the main flow. The main loop runs at 120 l/s and the bypass takes about 3.6 l/s, of which 3.4 l/s "
    "goes to the filter line and 0.2 l/s to the sampling line. "
    "Q: In the paper on staged optimisation, why does a fixed step size fail on the long-horizon task? "
    "A: Because no single step size suits both phases. The authors show that a step large enough to leave the early "
    "plateau makes the late phase diverge, while a small one never leaves the plateau, so they schedule it.")
ROUTED_STOP = True'''
OLD_CALC = '        if calc:  # calculation questions: SI units first'
NEW_CALC = ('        if STYLE_EXAMPLES:\n'
            '            system = f"{system.rstrip()} {_STYLE_EXAMPLES}"\n' + OLD_CALC)
CHANGELOG = '''# v146 change log

v146 = v143 + two invented style examples appended to the system prompt (only `main.py` differs).

'''


def main():
    src, dst = ROOT / 'dist/submission_v143_v135_titleroute_candidate', ROOT / 'dist/submission_v146_v143_examples_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_FLAG) == 1 and m.count(OLD_CALC) == 1
    p.write_text(m.replace(OLD_FLAG, NEW_FLAG).replace(OLD_CALC, NEW_CALC), encoding='utf-8')
    c = dst / 'CHANGELOG.md'
    c.write_text(CHANGELOG + c.read_text(encoding='utf-8-sig'), encoding='utf-8')


if __name__ == '__main__':
    main()
