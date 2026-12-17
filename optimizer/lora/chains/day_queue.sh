#!/bin/bash
# 20 Nov all-day GPU queue, after the night chain and round 2: v162 A/B, RAGTruth strength sweep, RAGTruth on the
# v161 contexts. Each step prints a *_DONE marker. Never edit while running.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
T=results/lora/titlelock
stop_ollama() {
  pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
  taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
}
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
}
until grep -q ROUND2_DONE results/lora/round2/finish_log.txt 2>/dev/null; do sleep 60; done
until [ -s results/evaluator_v2_20261014/ctx_v162/title_lock_log.json ]; do sleep 60; done
echo "day queue start $(date +%H:%M)"

# 1. v162 (title lock + refill to 48 named passages) against v156
$PY optimizer/lora/lock_ab.py prep v162 2>&1 | grep -E "LOCK_PREP|Error"
stop_ollama
for v in v156 v162; do
  mkdir -p $T/$v
  [ -s $T/gen_$v.jsonl ] || continue
  $PY optimizer/lora/gen_dev.py --prompts $T/gen_$v.jsonl --four-bit --out-dir $T/$v >> $T/gen_${v}_log.txt 2>&1
  echo "$v answers exit $? $(date +%H:%M)"; sleep 20
done
$PY optimizer/lora/lock_ab.py merge v162
start_ollama
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v161.jsonl $T/ans_v162.jsonl > $T/judge_v162_log.txt 2>&1
tail -9 $T/judge_v162_log.txt
echo "V162_DONE $(date +%H:%M)"

# 2. RAGTruth steering strength sweep on the base dev contexts
stop_ollama
$PY optimizer/lora/gen_dev.py --prompts results/lora/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir results/lora --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_rt --strengths 0.25 1.0 \
  --steer results/lora/steer_rt.pt >> results/lora/rt_sweep_gen_log.txt 2>&1
echo "rt sweep answers exit $? $(date +%H:%M)"
start_ollama
$PY optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_steer_rt_m0.25.jsonl \
  results/lora/dev_answers_steer_rt_m0.5.jsonl results/lora/dev_answers_steer_rt_m1.0.jsonl > results/lora/rt_sweep_judge_log.txt 2>&1
tail -12 results/lora/rt_sweep_judge_log.txt
echo "RT_SWEEP_DONE $(date +%H:%M)"

# 3. RAGTruth steering (0.5) on the v161 title-locked prompts
stop_ollama
mkdir -p $T/rt161
$PY optimizer/lora/gen_dev.py --prompts $T/prompts_v161.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $T/rt161 --ai-only results/evaluator_v2_20261014/ctx_v145 --tag rt --strengths 0.5 \
  --steer results/lora/steer_rt.pt >> $T/rt161_gen_log.txt 2>&1
echo "rt on v161 answers exit $? $(date +%H:%M)"
start_ollama
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v161.jsonl $T/rt161/dev_answers_rt_m0.5.jsonl > $T/judge_rt161_log.txt 2>&1
tail -9 $T/judge_rt161_log.txt
echo "COMBO_DONE $(date +%H:%M)"
echo "DAY_DONE $(date +%H:%M)"
