"""After generation 2 of the resumed prompt GA: if a prompt beats v82's (9c3c5b3804) on fitness, package it as v83 now."""
import ctypes, json, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'results/prompt_ga/progress.log'
start = log.read_text(encoding='utf-8').rfind('70 questions, population 5')
while True:
    try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception: pass
    text = log.read_text(encoding='utf-8')
    if re.search(r'generation 2:', text[start:]):
        break
    time.sleep(60)
recs = [json.loads(l) for l in (ROOT / 'results/prompt_ga/ledger.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
best = max((r for r in recs if r.get('genes')), key=lambda r: r['fitness'])
if best['key'] == '9c3c5b3804':
    msg = 'generation 2 found nothing better than v82 (9c3c5b3804); no new package'
else:
    out = subprocess.run([sys.executable, 'optimizer/package_ga_winner.py', '--key', best['key'], '--name', 'v83'],
                         cwd=ROOT, capture_output=True, text=True)
    msg = (f"generation 2 best {best['key']} fitness {best['fitness']:.4f} acc {best['accuracy']:.4f} tokens "
           f"{best['mean_tokens']:.0f} beats v82 -> {out.stdout.strip()}")
with open(log, 'a', encoding='utf-8') as f:
    f.write(time.strftime('%H:%M:%S') + ' [gen2-package] ' + msg + '\n')
