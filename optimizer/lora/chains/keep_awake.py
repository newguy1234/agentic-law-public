"""Hold a 'system required' request (no settings changed) while results/lora/BIG_RUNNING exists; idle sleep is
blocked, a closed lid or a manual sleep still sleeps. Ends on its own when the flag file is removed."""
import ctypes
import time
from pathlib import Path

FLAG = Path(__file__).resolve().parents[3] / 'results/lora/BIG_RUNNING'
ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
while FLAG.exists():
    ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)
    time.sleep(60)
ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS)
