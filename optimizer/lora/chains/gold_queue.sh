#!/bin/bash
# 24-25 Nov: steering towards QASA expert reference answers (gold_steer.py), loose push (adaptive, strength 0.5),
# AI dev answers, routed judge vs v156. Runs after cad_queue.sh.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
echo "gold waiting for AdaCAD $(date +%H:%M)"
until grep -q CAD_QUEUE_DONE $L/cad_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "gold start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
(cd optimizer/lora && $PY gold_steer.py --n 160) > $S/gold_log.txt 2>&1
grep -E "picked|GOLD_DONE|Error" $S/gold_log.txt
grep -q GOLD_DONE $S/gold_log.txt || { rm -f $L/BIG_RUNNING; echo "GOLD_QUEUE_DONE failed"; exit 1; }
sleep 20
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag gold --strengths 0.5 --steer $S/gold.pt > $S/gold_gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_gold_m0.5.jsonl > $S/gold_judge_log.txt 2>&1
grep -E "total|gains|losses" $S/gold_judge_log.txt
rm -f $L/BIG_RUNNING
echo "GOLD_QUEUE_DONE $(date +%H:%M)"
