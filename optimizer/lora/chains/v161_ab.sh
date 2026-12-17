#!/bin/bash
# v161 (title lock, no pruning) dev A/B against v156. Contexts on CPU now; GPU after the RAGTruth direction is saved,
# then the RAGTruth dev check and judging, then NIGHT_DONE (round2_finish.sh waits on it). Never edit while running.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
T=results/lora/titlelock
echo "v161 contexts start $(date +%H:%M)"
[ -s results/evaluator_v2_20261014/ctx_v161/title_lock_log.json ] || \
  $PY optimizer/lora/chains/ctx_v161.py > results/evaluator_v2_20261014/ctx_v161_log.txt 2>&1
grep -E "TITLE_LOCKS|contexts [0-9]|Error" results/evaluator_v2_20261014/ctx_v161_log.txt | tail -5
$PY optimizer/lora/lock_ab.py prep v161 2>&1 | grep -E "LOCK_PREP|Error"
[ -s $T/gen_v161.jsonl ] || { echo "no v161 requests"; exit 1; }
# take the GPU once the RAGTruth direction is saved (its dev answers run after v161)
until grep -qE "STEER_DONE|Error" results/lora/rt_steer_log.txt 2>/dev/null; do sleep 20; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process -Filter \"Name='bash.exe'\" | Where-Object { \$_.CommandLine -match 'ragtruth_chain\.sh' } | ForEach-Object { taskkill /PID \$_.ProcessId /T /F | Out-Null }; Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | Where-Object { \$_.CommandLine -match 'gen_dev\.py.*steer_rt|steer_vector\.py' } | ForEach-Object { taskkill /PID \$_.ProcessId /T /F | Out-Null }"
echo "ragtruth chain paused after its direction $(date +%H:%M)"; sleep 90
for v in v156 v161; do
  mkdir -p $T/$v
  [ -s $T/gen_$v.jsonl ] || continue
  $PY optimizer/lora/gen_dev.py --prompts $T/gen_$v.jsonl --four-bit --out-dir $T/$v >> $T/gen_${v}_log.txt 2>&1
  echo "$v answers exit $? $(date +%H:%M)"
  sleep 20
done
$PY optimizer/lora/lock_ab.py merge v161
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v161.jsonl > $T/judge_v161_log.txt 2>&1
tail -6 $T/judge_v161_log.txt
echo "V161_DONE $(date +%H:%M)"
# RAGTruth tail: dev answers with the saved direction, then judging
if grep -q STEER_DONE results/lora/rt_steer_log.txt; then
  pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
  taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
  $PY optimizer/lora/gen_dev.py --prompts results/lora/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
    --out-dir results/lora --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_rt --strengths 0.5 \
    --steer results/lora/steer_rt.pt >> results/lora/rt_dev_gen_log.txt 2>&1
  echo "rt dev answers exit $? $(date +%H:%M)"
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
  $PY optimizer/lora/judge_dev.py results/lora/dev_answers_base.jsonl results/lora/dev_answers_steer_cv_m0.5.jsonl \
    results/lora/dev_answers_steer_rt_m0.5.jsonl > results/lora/rt_judge_log.txt 2>&1
  tail -8 results/lora/rt_judge_log.txt
  echo "RT_DONE $(date +%H:%M)"
fi
echo "NIGHT_DONE $(date +%H:%M)"
