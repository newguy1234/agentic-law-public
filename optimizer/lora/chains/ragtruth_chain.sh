#!/bin/bash
# RAGTruth faithfulness direction, AI dev answers at 0.5, judge. Never edit while running.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
$PY optimizer/lora/steer_vector.py results/lora/train_star.jsonl results/lora/self/dev_answers_base.jsonl results/lora/steer_rt.pt \
  --no-star --extra results/lora/ragtruth_pairs.jsonl > results/lora/rt_steer_log.txt 2>&1
grep -E "steered|cosine|split-half|STEER_DONE|Error" results/lora/rt_steer_log.txt | tail -5
grep -q STEER_DONE results/lora/rt_steer_log.txt || exit 1
sleep 30
$PY optimizer/lora/gen_dev.py --prompts results/lora/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir results/lora --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_rt --strengths 0.5 \
  --steer results/lora/steer_rt.pt > results/lora/rt_dev_gen_log.txt 2>&1
echo "rt dev answers exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
$PY optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_steer_cv_m0.5.jsonl \
  results/lora/dev_answers_steer_rt_m0.5.jsonl > results/lora/rt_judge_log.txt 2>&1
tail -8 results/lora/rt_judge_log.txt
echo "RT_DONE $(date +%H:%M)"
