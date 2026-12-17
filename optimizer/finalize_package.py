"""Re-zip and preflight a package folder after manual edits (prompt, notes, flags); strips a UTF-8 BOM from
system_prompt.txt.

    python optimizer/finalize_package.py dist/submission_v88_fast_w100_candidate [--max-new-tokens 300]
"""
import argparse
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('folder', type=Path)
    ap.add_argument('--max-new-tokens', type=int)
    args = ap.parse_args()
    d = args.folder if args.folder.is_absolute() else ROOT / args.folder
    sp = d / 'system_prompt.txt'
    sp.write_text(sp.read_text(encoding='utf-8-sig').strip() + '\n', encoding='utf-8')
    if args.max_new_tokens:
        m = d / 'main.py'
        s = m.read_text(encoding='utf-8-sig')
        s, n = re.subn(r'^MAX_NEW_TOKENS = .*$', f'MAX_NEW_TOKENS = {args.max_new_tokens}  # cap from optimizer/cap_probe.py', s, count=1, flags=re.M)
        assert n == 1
        m.write_text(s, encoding='utf-8')
    subprocess.run([sys.executable, '-m', 'py_compile', str(d / 'main.py')], check=True)
    z = d.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(d.rglob('*')):
            if f.is_file() and '__pycache__' not in f.parts:
                zf.write(f, f.relative_to(d).as_posix())
    pre = ROOT / f'results/preflight_{d.name}.json'
    subprocess.run([sys.executable, str(ROOT / 'optimizer/submission_preflight.py'), str(z), '--folder', str(d), '--out', str(pre)],
                   cwd=ROOT, capture_output=True)
    r = json.loads(pre.read_text(encoding='utf-8'))
    print(f"{z.name}: {z.stat().st_size / 1e6:.0f} MB, preflight passed {r.get('passed')}, sha256 {r.get('sha256')}")


if __name__ == '__main__':
    main()
