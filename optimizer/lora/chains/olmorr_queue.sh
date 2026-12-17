#!/bin/bash
cd /c/Users/psypc2/Documents/GitHub/agentic-law
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe; O=results/lora/olmorr; mkdir -p $O
$PY optimizer/lora/olmo_rerank.py dump > $O/dump_log.txt 2>&1; echo "dump exit $? $(date +%H:%M)" >> $O/queue_log.txt
powershell -NoProfile -Command "Get-Process ollama* -ErrorAction SilentlyContinue | Stop-Process -Force" ; sleep 90
$PY optimizer/lora/olmo_rerank.py score > $O/score_log.txt 2>&1; echo "score exit $? $(date +%H:%M)" >> $O/queue_log.txt
$PY optimizer/lora/olmo_rerank.py build > $O/build_log.txt 2>&1; echo "build exit $? $(date +%H:%M)" >> $O/queue_log.txt
echo "OLMORR_DONE $(date +%H:%M)" >> $O/queue_log.txt
