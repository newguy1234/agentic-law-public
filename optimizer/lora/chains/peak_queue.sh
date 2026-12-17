#!/bin/bash
# 24 Nov: full AI dev test of v168b's steering (refusal + lying direction, peak probe layers 10-17, answer tokens,
# strength 1.0; results/lora/style/honest_peak.pt), then the routed judge against v156.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "peak start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag honest_peak --strengths 1.0 --steer $S/honest_peak.pt > $S/peak_gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_honest_peak_m1.jsonl > $S/peak_judge_log.txt 2>&1
grep -E "total|gains|losses" $S/peak_judge_log.txt
rm -f $L/BIG_RUNNING
echo "PEAK_QUEUE_DONE $(date +%H:%M)"
