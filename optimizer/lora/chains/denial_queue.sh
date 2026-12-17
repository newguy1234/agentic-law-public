#!/bin/bash
cd /c/Users/psypc2/Documents/GitHub/agentic-law
PY=.venv/Scripts/python.exe; D=results/lora/denial
$PY optimizer/lora/gen_dev.py --prompts $D/prompts.jsonl --four-bit --out-dir $D > $D/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)" >> $D/queue_log.txt
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
PYTHONIOENCODING=utf-8 $PY optimizer/lora/denial_retry.py judge > $D/judge_log.txt 2>&1
echo "DENIAL_DONE $(date +%H:%M)" >> $D/queue_log.txt
