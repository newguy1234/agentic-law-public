#!/bin/bash
# 23 Nov: steering AWAY from failure behaviours (refusal, very short answers). Direction = mean(good - bad) over 48
# contrast pairs (optimizer/lora/behav_pairs.py), cross-fitted by dev set (--fold), then AI dev answers at strength
# 0.5 and the routed judge against v156. Stops the answer search (GPU) first.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
B=$L/behav
mkdir -p $B
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "behav start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/steer_vector.py $L/train_star.jsonl $L/self/dev_answers_base.jsonl $B/behav.pt \
  --no-star --extra $B/pairs.jsonl --fold scidqa60 samples25,spiqaB60 > $B/steer_log.txt 2>&1
grep -E "pairs|steered|cosine|split-half|STEER_DONE|Error" $B/steer_log.txt | tail -6
grep -q STEER_DONE $B/steer_log.txt || { echo "steer failed"; rm -f $L/BIG_RUNNING; echo "BEHAV_QUEUE_DONE"; exit 1; }
ls $B
sleep 30
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $L --ai-only results/evaluator_v2_20261014/ctx_v145 --tag behav --strengths 0.5 \
  --steer $B/behav_no_scidqa60.pt@scidqa60 $B/behav_no_samples25_spiqaB60.pt@samples25,spiqaB60 > $B/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $L/dev_answers_behav_m0.5.jsonl > $B/judge_log.txt 2>&1
grep -E "total|gains|losses|Error" $B/judge_log.txt
rm -f $L/BIG_RUNNING
echo "BEHAV_QUEUE_DONE $(date +%H:%M)"
