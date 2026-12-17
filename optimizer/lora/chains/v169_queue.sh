#!/bin/bash
# 24 Nov: v169 dev test = refusal + lying steering (peak layers 10-17) gated by the wrong-answer probe (gate_probe.py)
# with per-token adaptive strength (adapt_calib.py). Only gate-flagged AI dev answers are generated; the rest copy v156.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
echo "v169 waiting for the gate $(date +%H:%M)"
until grep -q GATE_QUEUE_DONE $L/gate_queue_log.txt 2>/dev/null; do sleep 30; done
[ -f $S/gate_fired_dev.json ] || { echo "no gate; V169_QUEUE_DONE failed"; exit 1; }
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 30
(cd optimizer/lora && $PY adapt_calib.py ../../$S/honest_peak.pt ../../$S/honest_adapt.pt --n 24) > $S/calib_log.txt 2>&1
grep -E "projection|honest side|CALIB_DONE|Error" $S/calib_log.txt
grep -q CALIB_DONE $S/calib_log.txt || { rm -f $L/BIG_RUNNING; echo "V169_QUEUE_DONE failed"; exit 1; }
sleep 20
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag gated --strengths 1.0 --steer $S/honest_adapt.pt \
  --only-ids $S/gate_fired_dev.json > $S/gated_gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_gated_m1.jsonl > $S/gated_judge_log.txt 2>&1
grep -E "total|gains|losses" $S/gated_judge_log.txt
rm -f $L/BIG_RUNNING
echo "V169_QUEUE_DONE $(date +%H:%M)"
