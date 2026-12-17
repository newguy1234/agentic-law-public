#!/bin/bash
# After both day queues (or at 20:30 at the latest): zip and preflight v162 and v163 (CPU), write the summary.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=
PY=.venv/Scripts/python.exe
until grep -q QUEUE2_DONE results/lora/day2_log.txt 2>/dev/null || [ "$(date +%H%M)" -ge 2030 ]; do sleep 120; done
echo "final start $(date +%H:%M)"
for p in v162_titlelock_refill v163_titlelock_refill36; do
  d=dist/submission_${p}_candidate
  [ -f $d.zip ] || $PY optimizer/finalize_package.py $d 2>&1 | tail -1
  [ -f $d.zip ] && cp $d.zip dist/SUBMIT_NEXT_${p}.zip
done
$PY optimizer/lora/chains/day_summary.py
echo "FINAL_DONE $(date +%H:%M)"
