#!/bin/bash
# 25 Nov night: physics (facility) region. Accel-IR expert answers vs the model's own (length-matched), direction for
# facility questions (gold_steer.py --domain physics); DONES dev base answers; steered facility dev answers; judge.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
A=$L/accel
echo "physics waiting for gold $(date +%H:%M)"
until grep -q GOLD_QUEUE_DONE $L/gold_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "physics start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/gen_dev.py --prompts $A/prompts200.jsonl --four-bit --out-dir $A > $A/base_gen_log.txt 2>&1
echo "accel base answers exit $? $(date +%H:%M)"
sleep 20
(cd optimizer/lora && $PY gold_steer.py --domain physics --n 200 --regions 1) > $S/gold_physics_log.txt 2>&1
grep -E "picked|GOLD_DONE|Error" $S/gold_physics_log.txt
grep -q GOLD_DONE $S/gold_physics_log.txt || { rm -f $L/BIG_RUNNING; echo "PHYSICS_QUEUE_DONE failed"; exit 1; }
sleep 20
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --sets dones --out-dir $L > $S/dones_base_gen_log.txt 2>&1
echo "DONES dev base answers exit $? $(date +%H:%M)"
sleep 20
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets dones samples25 --out-dir $S \
  --only-ids $S/facility_dev_ids.json --tag physics --strengths 0.5 --steer $S/gold_physics.pt > $S/physics_gen_log.txt 2>&1
echo "physics dev answers exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_physics_m0.5.jsonl > $S/physics_judge_log.txt 2>&1
$PY - <<'P'
import json
b = json.load(open('results/lora/dev_answers_base.routed.judged.json', encoding='utf-8'))
p = json.load(open('results/lora/style/dev_answers_physics_m0.5.routed.judged.json', encoding='utf-8'))
ids = [k for k in p if k in b]
print(f'facility dev: physics steering {sum(p[k]["ok"] for k in ids)} vs v156 {sum(b[k]["ok"] for k in ids)} of {len(ids)}')
print('gains', [k for k in ids if p[k]['ok'] and not b[k]['ok']]); print('losses', [k for k in ids if b[k]['ok'] and not p[k]['ok']])
P
rm -f $L/BIG_RUNNING
echo "PHYSICS_QUEUE_DONE $(date +%H:%M)"
