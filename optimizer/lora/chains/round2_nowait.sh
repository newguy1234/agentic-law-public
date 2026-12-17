#!/bin/bash
# Steering refinement round (STaR-style) after the strength-0.5 dev judgment. Never edit this file while it runs.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
R=results/lora/round2
stop_ollama() {
  pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
  taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
}
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1
  until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
}
echo "round2 start $(date +%H:%M)"
stop_ollama
$PY optimizer/lora/gen_dev.py --prompts $R/prompts.jsonl --four-bit --skip-base --out-dir $R --steer results/lora/steer_star.pt \
  --tag round1 --strengths 0.5 > $R/gen_log.txt 2>&1
echo "steered training answers exit $? $(date +%H:%M)"
start_ollama
$PY optimizer/lora/steer_round.py pairs $R/dev_answers_round1_m0.5.jsonl $R/pairs.jsonl 2>&1 | tail -2
[ -s $R/pairs.jsonl ] || { echo "no new pairs"; exit 1; }
stop_ollama
$PY optimizer/lora/steer_vector.py results/lora/train_star.jsonl results/lora/self/dev_answers_base.jsonl results/lora/steer_r2.pt \
  --reuse results/lora/steer_star_contrasts.pt --extra $R/pairs.jsonl --fold scidqa60 samples25,spiqaB60 > $R/steer_log.txt 2>&1
grep -E "reused|steered|cosine|split-half|STEER_DONE|Error" $R/steer_log.txt | tail -5
grep -q STEER_DONE $R/steer_log.txt || exit 1
sleep 30
$PY optimizer/lora/gen_dev.py --prompts results/lora/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir results/lora --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_r2cv --strengths 0.5 \
  --steer results/lora/steer_r2_no_scidqa60.pt@scidqa60 results/lora/steer_r2_no_samples25_spiqaB60.pt@samples25,spiqaB60 > $R/dev_gen_log.txt 2>&1
echo "round2 dev answers exit $? $(date +%H:%M)"
start_ollama
$PY optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_steer_cv_m0.5.jsonl results/lora/dev_answers_steer_r2cv_m0.5.jsonl 2>&1 | tail -8
echo "ROUND2_DONE $(date +%H:%M)"
