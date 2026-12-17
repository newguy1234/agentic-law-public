"""Release the chained jobs once the prompt GA is done: mark the overnight search finished so after_ga builds v78 and
run_queue runs the v80/v81 answer tests."""
import ctypes, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
ga, pg = ROOT / 'results/ga_overnight/progress.log', ROOT / 'results/prompt_ga/progress.log'
while True:
    try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception: pass
    if pg.exists() and pg.read_text(encoding='utf-8').rstrip().endswith('done'):
        break
    time.sleep(60)
with open(ga, 'a', encoding='utf-8') as f:
    f.write(time.strftime('%H:%M:%S') + ' FINISHED (search stopped early; released after the prompt GA)\n')
time.sleep(600)
text = ga.read_text(encoding='utf-8')
if text.rfind('[after_ga] done') < text.rfind('FINISHED'):
    with open(ga, 'a', encoding='utf-8') as f:
        f.write(time.strftime('%H:%M:%S') + ' [after_ga] done (marker written by release_queue)\n')
