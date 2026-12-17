"""After the prompt GA finishes, package its best individual (highest fitness) as v83 automatically."""
import ctypes, json, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
log = ROOT / 'results/prompt_ga/progress.log'
while not (log.exists() and log.read_text(encoding='utf-8').rstrip().endswith('done')):
    try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception: pass
    time.sleep(60)
recs = [json.loads(l) for l in (ROOT / 'results/prompt_ga/ledger.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
best = max((r for r in recs if r.get('genes')), key=lambda r: r['fitness'])
out = subprocess.run([sys.executable, 'optimizer/package_ga_winner.py', '--key', best['key'], '--name', 'v83'],
                     cwd=ROOT, capture_output=True, text=True)
with open(log, 'a', encoding='utf-8') as f:
    f.write(time.strftime('%H:%M:%S') + f" [auto-package] best {best['key']} fitness {best['fitness']:.4f} acc {best['accuracy']:.4f} "
            f"tokens {best['mean_tokens']:.0f} -> {out.stdout.strip()} {out.stderr.strip()[-300:]}\n")
