"""Queued test of v80 (Adaptive-k passage cut-off): waits until ga_overnight and after_ga have finished, builds v80
contexts for the 25 public samples and 45 DONES dev questions (CPU), compares answers with v76 (local OLMo + binary
judge), zips and preflights v80, and writes results/adaptive_k/REPORT.md. Keeps Windows awake while it runs.

    python optimizer/after_adaptive.py
"""
import ctypes
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/adaptive_k'
PKG = ROOT / 'dist/submission_v80_adaptive_k_candidate'
GA_LOG = ROOT / 'results/ga_overnight/progress.log'


def awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def log(msg):
    OUT.mkdir(parents=True, exist_ok=True)
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(OUT / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(args, env=None):
    r = subprocess.run(args, cwd=ROOT, env=env, capture_output=True, text=True, encoding='utf-8', errors='replace')
    return r.stdout + r.stderr[-1500:]


def main():
    awake()
    log('waiting for the overnight search and the v78 build to finish')
    deadline = time.time() + 14 * 3600
    while time.time() < deadline:
        text = GA_LOG.read_text(encoding='utf-8') if GA_LOG.exists() else ''
        if re.search(r'^\S+ FINISHED', text, re.M) and text.rfind('[after_ga] done') > text.rfind('FINISHED'):
            break
        time.sleep(120)
        awake()
    log('starting v80 context builds')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='12')
    (E / 'v80').mkdir(exist_ok=True)
    for qfile, corpus, out in (('dev_samples25.json', 'public_complete', 'contexts_samples25.json'),
                               ('dev_dones.json', 'dones_complete', 'contexts_dones.json')):
        o = run([sys.executable, 'optimizer/dev_contexts.py', '--package', str(PKG), '--corpus',
                 f'data/eval_corpus/{corpus}', '--questions', str(E / qfile), '--out', str(E / 'v80' / out)], env)
        log(f'{out}: ' + ' '.join(l for l in o.splitlines() if 'FINISHED' in l))
        awake()
    results = {}
    for base, cand, name in (('v76/contexts_samples25.json', 'v80/contexts_samples25.json', 'samples'),
                             ('v76/contexts_dones.json', 'v80/contexts_dones.json', 'dones')):
        o = run([sys.executable, 'optimizer/dev_eval.py', '--binary-only', '--baseline', str(E / base), '--candidate',
                 str(E / cand), '--out', str(E / f'v80_{name}_eval')])
        results[name] = [l for l in o.splitlines() if l.startswith('all ')]
        log(f'{name}: {results[name]}')
        awake()
    tokens = {}
    for name, f in (('v76', 'v76/contexts_dones.json'), ('v80', 'v80/contexts_dones.json')):
        try:
            items = json.loads((E / f).read_text(encoding='utf-8'))
            tokens[name] = round(sum(len(i['contexts']['candidate']) for i in items) / len(items) / 4.2)
        except Exception:
            pass
    z = PKG.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(PKG.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                zf.write(p, p.relative_to(PKG).as_posix())
    run([sys.executable, 'optimizer/submission_preflight.py', str(z), '--folder', str(PKG), '--out',
         'results/preflight_v80.json'])
    pre = json.loads((ROOT / 'results/preflight_v80.json').read_text(encoding='utf-8'))
    lines = ['# v80 Adaptive-k test', '', f'Written {time.strftime("%Y-%m-%d %H:%M")}.', '',
             'v80 = v76 + Adaptive-k: candidates cut at the largest reranker-score drop (min 8, within top 40), '
             'passages of named papers never cut.', '',
             f"- 25 samples, v76 -> v80: {results.get('samples')}",
             f"- 45 DONES, v76 -> v80: {results.get('dones')}",
             f'- Mean context size (approx. tokens, DONES): {tokens}',
             f"- Package: {z.name}, preflight passed {pre.get('passed')}, sha256 {pre.get('sha256')}", '',
             'Read: the noise floor is about 6 flips per 110 questions; upload v80 only if it is not worse on both sets.']
    (OUT / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    log('done')


if __name__ == '__main__':
    main()
