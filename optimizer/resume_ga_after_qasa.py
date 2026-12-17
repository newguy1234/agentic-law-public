"""Resume the prompt GA as soon as the QASA validation has written both reports."""
import subprocess, sys, time, ctypes
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
reports = [ROOT / 'results/qasa_validation/best_short/report.json', ROOT / 'results/qasa_validation/v76/report.json']
while not all(p.exists() for p in reports):
    try: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
    except Exception: pass
    time.sleep(60)
subprocess.run([sys.executable, 'optimizer/prompt_ga.py', '--generations', '3'], cwd=ROOT)
