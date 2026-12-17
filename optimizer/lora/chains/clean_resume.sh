#!/bin/bash
# 26 Nov: resume clean_queue.sh after it stopped at 13:28 on 25 Nov (33/145 dev answers); gen_dev skips finished ids.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
C=$L/clean
echo "clean resume $(date +%H:%M)"
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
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
