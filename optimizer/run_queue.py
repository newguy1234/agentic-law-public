"""Faster queue: build v80 and v81 contexts now on the CPU (while Phase C answers on the GPU), skip the v77-default
answers in Phase C, then run the v80 and v81 answer tests as soon as the overnight search and the v78 build finish.
Keeps Windows awake.

    python optimizer/run_queue.py
"""
import ctypes
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GA_LOG = ROOT / 'results/ga_overnight/progress.log'
LOG = ROOT / 'results/run_queue.log'
NOTES = {
    'v80': 'v80 = v76 + Adaptive-k (cut at the largest reranker-score drop, min 8 passages, named papers kept).',
    'v81': 'v81 = v76 + exponent fix + table probe 8 + 80 candidates + 5 neighbour anchors + 4 library passages; '
           '9k budget and figure passages kept.',
}
PKGS = {'v80': 'dist/submission_v80_adaptive_k_candidate', 'v81': 'dist/submission_v81_best_free_candidate'}


def awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception:
        pass


def log(msg):
    line = time.strftime('%H:%M:%S ') + msg
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def kill_v77_answers():
    """Stop the Phase C answer run for v77_default (ga_overnight then records an error and moves on to v76)."""
    ps = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { $_.CommandLine -match "
          "'answers.v77_default' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force; $_.ProcessId }")
    r = subprocess.run(['powershell', '-NoProfile', '-Command', ps], capture_output=True, text=True)
    return r.stdout.split()


def step(name, phase):
    cmd = [sys.executable, 'optimizer/queued_test.py', '--package', PKGS[name], '--name', name, '--phase', phase,
           '--note', NOTES[name]]
    subprocess.run(cmd, cwd=ROOT)
    awake()


def main():
    awake()
    log('building v80 and v81 contexts on CPU now')
    for name in ('v80', 'v81'):
        step(name, 'build')
        log(f'{name} contexts built')
    log('waiting for the search (Phase C) and the v78 build; skipping v77_default answers')
    while True:
        killed = kill_v77_answers()
        if killed:
            log(f'stopped v77_default answer run (pids {killed})')
        text = GA_LOG.read_text(encoding='utf-8') if GA_LOG.exists() else ''
        if 'FINISHED' in text and text.rfind('[after_ga] done') > text.rfind('FINISHED'):
            break
        time.sleep(30)
        awake()
    for name in ('v80', 'v81'):
        log(f'{name} answer test')
        step(name, 'eval')
        log(f'{name} done')
    log('queue finished')


if __name__ == '__main__':
    main()
