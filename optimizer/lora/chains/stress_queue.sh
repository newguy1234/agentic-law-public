#!/bin/bash
# 25 Nov: judge stress test (judge_stress.py): known-verdict controls from the human references + seed repeat.
# Grading only, on the experiment server. Runs after physics_queue.sh.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
echo "stress waiting for physics $(date +%H:%M)"
until grep -q PHYSICS_QUEUE_DONE $L/physics_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "stress start $(date +%H:%M)"
curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null || \
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_stress.py > results/judge_stress/stress_log.txt 2>&1
echo "stress exit $? $(date +%H:%M)"
sed -n '/right verdicts/,$p' results/judge_stress/stress_log.txt
rm -f $L/BIG_RUNNING
echo "STRESS_QUEUE_DONE $(date +%H:%M)"
