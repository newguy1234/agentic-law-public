"""Unattended follow-up to ga_overnight.py: keeps Windows awake while the search runs, waits for it to finish, then
builds a v78 candidate package from the best configuration, zips it, runs preflight, and appends a recommendation to
results/ga_overnight/REPORT.md. Nothing is uploaded.

    python optimizer/after_ga.py [--dry-run]
"""
import argparse
import ctypes
import json
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/ga_overnight'
BASE = ROOT / 'dist/submission_v77_math_text_candidate'
NOTES_FROM = ROOT / 'dist/submission_v76_v73_more_notes_candidate/figure_notes.json'
TARGET = ROOT / 'dist/submission_v78_ga_candidate'
STOP_WAITING = time.mktime(time.strptime(time.strftime('%Y-%m-%d') + ' 22:45', '%Y-%m-%d %H:%M'))


def keep_awake():
    try:  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED: no idle sleep while this process lives; released on exit
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def log(msg):
    line = time.strftime('%H:%M:%S ') + '[after_ga] ' + msg
    print(line, flush=True)
    with open(OUT / 'progress.log', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def ledger():
    p = OUT / 'ledger.jsonl'
    return [json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()] if p.exists() else []


def set_constant(src, name, value):
    pat = re.compile(rf'^{name} = .*$', re.M)
    if not pat.search(src):
        return src, False
    return pat.sub(f'{name} = {value!r}  # set by ga_overnight best configuration', src, count=1), True


def build(cfg, dst):
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(BASE, dst, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy(NOTES_FROM, dst / 'figure_notes.json')
    main = dst / 'main.py'
    src = main.read_text(encoding='utf-8-sig')
    changed = []
    for name, value in {**cfg['index'], **cfg['select']}.items():
        src, ok = set_constant(src, name, value)
        if ok:
            changed.append(f'{name}={value!r}')
    main.write_text(src, encoding='utf-8')
    z = dst.with_suffix('.zip')
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(dst.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts:
                zf.write(p, p.relative_to(dst).as_posix())
    pre = ROOT / 'results/preflight_v78.json'
    subprocess.run([sys.executable, str(ROOT / 'optimizer/submission_preflight.py'), str(z), '--folder', str(dst),
                    '--out', str(pre)], cwd=ROOT, capture_output=True, text=True)
    rep = json.loads(pre.read_text(encoding='utf-8')) if pre.exists() else {}
    return changed, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()
    keep_awake()
    if not args.dry_run:
        log('waiting for ga_overnight to finish (keeping the PC awake)')
        while time.time() < STOP_WAITING:
            text = (OUT / 'progress.log').read_text(encoding='utf-8') if (OUT / 'progress.log').exists() else ''
            if re.search(r'^\S+ FINISHED', text, re.M):
                break
            time.sleep(120)
            keep_awake()
    recs = ledger()
    if not recs:
        log('no ledger records; nothing to build')
        return
    best = max(recs, key=lambda r: r['fitness'])
    answers = {}
    for label in ('ga_best', 'v77_default', 'v76_default'):
        p = OUT / 'answers' / label / 'report.json'
        if p.exists():
            answers[label] = json.loads(p.read_text(encoding='utf-8'))
    dst = TARGET if not args.dry_run else ROOT / 'results/ga_overnight/dry_run_package'
    changed, pre = build(best['config'], dst)
    v76 = answers.get('v76_default', {}).get('balanced')
    gab = answers.get('ga_best', {}).get('balanced')
    v77 = answers.get('v77_default', {}).get('balanced')
    if gab is not None and v76 is not None:
        verdict = ('GA best answered better than the v76 default locally; v78 is worth a test upload'
                   if gab > v76 + 0.02 else
                   'GA best did not beat the v76 default by more than noise; keep uploading v76')
    else:
        verdict = 'answer comparison incomplete; decide from coverage only with care (keep v76 if unsure)'
    lines = ['', '## After-run summary (after_ga.py)', '',
             f"- Best configuration by coverage: {best['key']} ({best['phase']}), fitness {best['fitness']:.4f}, "
             f"DONES {best['domains'].get('DONES', 0):.4f}, AI {best['domains'].get('AI', 0):.4f}.",
             f"- Settings written into {dst.name}: {', '.join(changed)}.",
             f"- Package: {dst.name}.zip, preflight passed: {pre.get('passed')}, sha256 {pre.get('sha256')}.",
             f"- Local answers (binary judge, balanced): ga_best {gab}, v77_default {v77}, v76_default {v76}.",
             f'- Verdict: {verdict}.', '']
    with open(OUT / 'REPORT.md', 'a', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    log('done: ' + verdict)


if __name__ == '__main__':
    main()
