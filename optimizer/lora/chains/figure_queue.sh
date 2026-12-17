#!/bin/bash
# 26 Nov: figure steering. Expert-answer direction from SPIQA test-C figure/table questions (figure_requests.py,
# gold_steer.py --domain figure), applied only to figure questions (question names a figure/table/plot, or a
# figure/table caption is among the top 3 passages: 35 of 135 AI dev questions). Also the gold and clean directions
# on the same gated questions. Judge v2 ranking at the end. Runs after clean_resume.sh.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
F=$L/figure
CTX=results/evaluator_v2_20261014/ctx_v145
echo "figure waiting for the re-steer $(date +%H:%M)"
until grep -q CLEAN_QUEUE_DONE $L/clean_resume_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "figure start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/gen_dev.py --prompts $F/prompts200.jsonl --four-bit --sets figtrain --out-dir $F > $F/base_gen_log.txt 2>&1
echo "training base answers exit $? $(wc -l < $F/dev_answers_base.jsonl) $(date +%H:%M)"
sleep 20
(cd optimizer/lora && $PY gold_steer.py --domain figure --n 200 --regions 1) > $F/steer_log.txt 2>&1
grep -E "picked|GOLD_DONE|Error" $F/steer_log.txt
GATE="--only-ids $F/gate_fired_dev.json"
COMMON="--prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 --out-dir $F/dev --ai-only $CTX $GATE"
sleep 20
grep -q GOLD_DONE $F/steer_log.txt && $PY optimizer/lora/gen_dev.py $COMMON --tag figure --strengths 0.5 1.0 --steer $L/style/gold_figure.pt > $F/dev/gen_figure_log.txt 2>&1
echo "figure dev exit $? $(date +%H:%M)"
sleep 20
$PY optimizer/lora/gen_dev.py $COMMON --tag goldfig --strengths 0.5 --steer $L/style/gold.pt > $F/dev/gen_goldfig_log.txt 2>&1
echo "gold on figure qs exit $? $(date +%H:%M)"
sleep 20
$PY optimizer/lora/gen_dev.py $COMMON --tag cleanfig --strengths 0.5 \
  --steer $L/clean/steer_clean_no_scidqa60.pt@scidqa60 $L/clean/steer_clean_no_samples25_spiqaB60.pt@samples25,spiqaB60 > $F/dev/gen_cleanfig_log.txt 2>&1
echo "clean on figure qs exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_v2_rank.py > results/judge_v2_rank_log3.txt 2>&1
grep -E "live" results/judge_v2_rank_log3.txt
rm -f $L/BIG_RUNNING
echo "FIGURE_QUEUE_DONE $(date +%H:%M)"
