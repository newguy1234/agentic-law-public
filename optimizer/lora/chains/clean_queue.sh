#!/bin/bash
# 25 Nov: re-steer with judge-v2-clean labels (clean_steer.py), AI dev answers at 0.5 cross-fitted, judge v2 ranking.
# Runs after the judge v2 ranking (results/judge_v2/rank.json).
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
C=$L/clean
mkdir -p $C; cp $L/style/dev_answers_base.jsonl $C/  # gen_dev copies base answers for non-AI rows from the out dir
echo "clean waiting for the v2 ranking $(date +%H:%M)"
until [ -f results/judge_v2/rank.json ]; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "label start $(date +%H:%M)"
$PY optimizer/lora/clean_steer.py label > $C/label_log.txt 2>&1
tail -2 $C/label_log.txt
grep -q LABEL_DONE $C/label_log.txt || { rm -f $L/BIG_RUNNING; echo "CLEAN_QUEUE_DONE failed (label)"; exit 1; }
$PY optimizer/lora/clean_steer.py build > $C/build_log.txt 2>&1
cat $C/build_log.txt
grep -q BUILD_DONE $C/build_log.txt || { rm -f $L/BIG_RUNNING; echo "CLEAN_QUEUE_DONE failed (build)"; exit 1; }
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $C --ai-only results/evaluator_v2_20261014/ctx_v145 --tag clean --strengths 0.5 \
  --steer $C/steer_clean_no_scidqa60.pt@scidqa60 $C/steer_clean_no_samples25_spiqaB60.pt@samples25,spiqaB60 > $C/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
mv results/judge_v2/rank.json results/judge_v2/rank_before_clean.json
$PY optimizer/lora/judge_v2_rank.py > results/judge_v2_rank_log2.txt 2>&1
grep -E "^v156|^v159|^v164|^v168b|^gold|^clean" results/judge_v2_rank_log2.txt
rm -f $L/BIG_RUNNING
echo "CLEAN_QUEUE_DONE $(date +%H:%M)"
