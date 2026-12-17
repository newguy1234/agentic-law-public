"""v93: back to v84's answer behaviour, keeping only answer-neutral speed changes (results/CHANGE_LEDGER.md).

    v93_base   = v91 with MAX_NEW_TOKENS 800, "under 150 words", no guidance/length budget, no table gating,
                 no colour-map passages  (keeps: parallel parsing, sense cache, parallel term mining, prompt lookup,
                 arithmetic check, figure-note fixes, 140 notes)
    v93_guided = v93_base + the intent/target-document guidance line (length still v84's)

    python optimizer/make_v93.py
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build(name, guided):
    src, dst = ROOT / 'dist/submission_v91_colormap_candidate', ROOT / f'dist/submission_{name}_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    for f in ('figure_colormap.py', 'figure_ocr.py', 'ocr_data.py', 'ocr_train.py', 'ocr_crnn.pt'):
        (dst / f).unlink()  # colour maps removed until answer-tested
    shutil.copy(ROOT / 'optimizer/arith_check.py', dst / 'arith_check.py')  # "615, 166.5" splice fix
    m = dst / 'main.py'
    s = m.read_text(encoding='utf-8-sig')
    for k, v in (('PARSE_WORKERS', '1  # no fork pool: forking after CUDA/thread pools are live can deadlock (never ran on the server)'),
                 ('MAX_NEW_TOKENS', '800  # v84 length: no hard truncation (ledger #8)'),
                 ('GATE_TABLES', 'False  # ledger #2: not answer-tested on DONES'),
                 ('FIGURE_COLORMAP', 'False  # ledger #13: not answer-tested'),
                 ('ANSWER_GUIDANCE', f'{guided!r}  # ledger #10')):
        s, n = re.subn(rf'^{k} = .*$', f'{k} = {v}', s, count=1, flags=re.M)
        assert n == 1, k
    if guided:  # guidance line yes, per-part length budget no: keep v84's length
        old = '                words, cap = length_budget(question, 100, MAX_NEW_TOKENS)\n'
        assert s.count(old) == 1
        s = s.replace(old, '                words, cap = 150, MAX_NEW_TOKENS  # v84 length (ledger #8, #11)\n')
    m.write_text(s, encoding='utf-8')
    tp = dst / 'terms.py'  # term mining sequential as in v84 (no fork pool)
    t = tp.read_text(encoding='utf-8-sig')
    assert '    if len(todo) > 8:\n' in t
    tp.write_text(t.replace('    if len(todo) > 8:\n', '    if False:  # v93: no fork pool (see main.PARSE_WORKERS)\n'), encoding='utf-8')
    p = dst / 'system_prompt.txt'
    p.write_text(p.read_text(encoding='utf-8-sig').replace('under 100 words', 'under 150 words'), encoding='utf-8')
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    build('v93_base', False)
    build('v93_guided', True)
