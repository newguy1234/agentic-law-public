#!/bin/bash
# Round 2 tail (direction rebuilt on CPU after a NaN pair): cross-fitted AI dev answers at 0.5 and judging.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
R=results/lora/round2
until grep -q NIGHT_DONE results/lora/night_log.txt; do sleep 60; done
pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
$PY optimizer/lora/gen_dev.py --prompts results/lora/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir results/lora --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_r2cv --strengths 0.5 \
  --steer results/lora/steer_r2_no_scidqa60.pt@scidqa60 results/lora/steer_r2_no_samples25_spiqaB60.pt@samples25,spiqaB60 > $R/dev_gen_log.txt 2>&1
echo "round2 dev answers exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
$PY optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_steer_cv_m0.5.jsonl results/lora/dev_answers_steer_r2cv_m0.5.jsonl > $R/judge_log.txt 2>&1
tail -8 $R/judge_log.txt
echo "ROUND2_DONE $(date +%H:%M)"
