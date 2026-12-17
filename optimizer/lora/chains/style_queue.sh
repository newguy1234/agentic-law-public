#!/bin/bash
# 23 Nov night: style-only steering direction (style_steer.py), steered on generated tokens only, AI dev answers at
# strength 1.0, then the routed judge against v156. Deadline for a package: 02:00.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
mkdir -p $S
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "style start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/style_steer.py --n 48 --out $S/style.pt > $S/steer_log.txt 2>&1
echo "direction exit $? $(date +%H:%M)"; grep -E "held-out|picked|STYLE_DONE|Error" $S/steer_log.txt
grep -q STYLE_DONE $S/steer_log.txt || { rm -f $L/BIG_RUNNING; echo "STYLE_QUEUE_DONE failed"; exit 1; }
sleep 30
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag style --strengths 1.0 --steer $S/style.pt > $S/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_style_m1.jsonl > $S/judge_log.txt 2>&1
grep -E "total|gains|losses" $S/judge_log.txt
rm -f $L/BIG_RUNNING
echo "STYLE_QUEUE_DONE $(date +%H:%M)"
