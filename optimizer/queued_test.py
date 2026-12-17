"""Queued answer test of a candidate package against v76: waits until a log file contains a marker, builds the
candidate's contexts for the 25 public samples and 45 DONES dev questions (CPU), compares answers with v76 (local OLMo
+ binary judge), zips and preflights the package, and writes results/<name>/REPORT.md. Keeps Windows awake.

    python optimizer/queued_test.py --package dist/<pkg> --name v81 --wait-log results/adaptive_k/progress.log --wait-for done
"""
import argparse
import ctypes
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'


def awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--wait-log', type=Path)
    ap.add_argument('--wait-for', default='done')
    ap.add_argument('--note', default='')
    ap.add_argument('--phase', choices=['all', 'build', 'eval'], default='all',
                    help='build: contexts only (CPU); eval: answers, package, report (contexts must exist)')
    args = ap.parse_args()
    out = ROOT / 'results' / args.name
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = time.strftime('%H:%M:%S ') + msg
        print(line, flush=True)
        with open(out / 'progress.log', 'a', encoding='utf-8') as f:
            f.write(line + '\n')

    def run(cmd, env=None):
        r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
        return r.stdout + r.stderr[-1500:]

    awake()
    if args.wait_log:
        log(f'waiting for "{args.wait_for}" in {args.wait_log}')
        deadline = time.time() + 16 * 3600
        while time.time() < deadline:
            p = ROOT / args.wait_log
            if p.exists() and any(l.rstrip().endswith(args.wait_for) for l in p.read_text(encoding='utf-8').splitlines()):
                break
            time.sleep(120)
            awake()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='12')
    (E / args.name).mkdir(exist_ok=True)
    if args.phase in ('all', 'build'):
        for qfile, corpus, fname in (('dev_samples25.json', 'public_complete', 'contexts_samples25.json'),
                                     ('dev_dones.json', 'dones_complete', 'contexts_dones.json')):
            o = run([sys.executable, 'optimizer/dev_contexts.py', '--package', str(args.package), '--corpus',
                     f'data/eval_corpus/{corpus}', '--questions', str(E / qfile), '--out', str(E / args.name / fname)], env)
            log(f'{fname}: ' + ' '.join(l for l in o.splitlines() if 'FINISHED' in l))
            awake()
        if args.phase == 'build':
            log('contexts built')
            return
    results = {}
    for fname, label in (('contexts_samples25.json', 'samples'), ('contexts_dones.json', 'dones')):
        o = run([sys.executable, 'optimizer/dev_eval.py', '--binary-only', '--baseline', str(E / 'v76' / fname),
                 '--candidate', str(E / args.name / fname), '--out', str(E / f'{args.name}_{label}_eval')])
        results[label] = [l for l in o.splitlines() if l.startswith('all ')]
        log(f'{label}: {results[label]}')
        awake()
    z = args.package.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(args.package.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                zf.write(p, p.relative_to(args.package).as_posix())
    pre_path = ROOT / f'results/preflight_{args.name}.json'
    run([sys.executable, 'optimizer/submission_preflight.py', str(z), '--folder', str(args.package), '--out', str(pre_path)])
    pre = json.loads(pre_path.read_text(encoding='utf-8')) if pre_path.exists() else {}
    lines = [f'# {args.name} answer test', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}. {args.note}', '',
             f"- 25 samples, v76 -> {args.name}: {results.get('samples')}",
             f"- 45 DONES, v76 -> {args.name}: {results.get('dones')}",
             f"- Package: {z.name}, preflight passed {pre.get('passed')}, sha256 {pre.get('sha256')}", '',
             'Read: the noise floor is about 6 flips per 110 questions; prefer it over v76 only if it is not worse on both sets.']
    (out / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    log('done')


if __name__ == '__main__':
    main()
