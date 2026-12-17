#!/bin/bash
# Takes over from honest_queue.sh once the refusal + lie contrasts exist: layers are re-picked as in SAPLMA (Azaria &
# Mitchell 2023: per-layer probe accuracy telling the true answer from the lying / refusing copy), then AI dev answers
# with prompt-lookup decoding (same greedy output, fewer passes), routed judge, and v168 if it beats v156.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
echo "honest2 waiting $(date +%H:%M)"
until grep -q STYLE_DONE $S/honest_log.txt 2>/dev/null; do sleep 3; done
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { \$_.ProcessId -ne \$PID -and \$_.CommandLine -match 'honest_queue|gen_dev|keep_awake' } | ForEach-Object { Stop-Process -Id \$_.ProcessId -Force -ErrorAction SilentlyContinue }"
echo "honest_queue stopped $(date +%H:%M)"
rm -f $S/dev_answers_honest_m1.jsonl
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
CUDA_VISIBLE_DEVICES= $PY optimizer/lora/style_steer.py --out $S/honest.pt --contrasts $S/honest_contrasts.pt \
  --traits refusal,lie_ins,lie_num --pick probe > $S/honest_probe_log.txt 2>&1
grep -E "probe|  [0-9]+:|held-out|picked|STYLE_DONE|Error" $S/honest_probe_log.txt
grep -q STYLE_DONE $S/honest_probe_log.txt || { rm -f $L/BIG_RUNNING; echo "HONEST_QUEUE_DONE failed"; exit 1; }
sleep 20
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag honest --strengths 1.0 --steer $S/honest.pt > $S/honest_gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_honest_m1.jsonl > $S/honest_judge_log.txt 2>&1
grep -E "total|gains|losses" $S/honest_judge_log.txt
N=$(grep -oE "dev_answers_honest_m1.jsonl: total [0-9]+" $S/honest_judge_log.txt | grep -oE "[0-9]+$")
B=$(grep -oE "dev_answers_base.jsonl: total [0-9]+" $S/honest_judge_log.txt | grep -oE "[0-9]+$")
echo "honest steering $N vs base $B"
if [ -n "$N" ] && [ -n "$B" ] && [ "$N" -gt "$B" ]; then
  D=dist/submission_v168_honest_steer_candidate
  CUDA_VISIBLE_DEVICES= $PY optimizer/make_v159.py $S/honest.pt 1.0 --dst $D
  CUDA_VISIBLE_DEVICES= $PY optimizer/finalize_package.py $D 2>&1 | tail -3
  [ -f $D.zip ] && cp $D.zip dist/SUBMIT_NEXT_v168_honest_steer.zip && echo "BUILT dist/SUBMIT_NEXT_v168_honest_steer.zip"
fi
rm -f $L/BIG_RUNNING
echo "HONEST_QUEUE_DONE $(date +%H:%M)"
