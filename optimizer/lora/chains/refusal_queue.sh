#!/bin/bash
# 23 Nov night: v156's wrong dev answers show one bad trait (says the paper "does not state" it: 61% correct vs 75%);
# agreeing openers, hedges, filler and short answers are not worse there. So after style_steer.py has computed the
# four-trait contrasts, stop style_queue.sh and steer with the refusal trait only (answer tokens, strength 1.0), judge,
# and build v168 if it beats v156 on dev.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
QPID=${1:?style_queue bash pid}
echo "refusal queue waiting $(date +%H:%M)"
until grep -q "direction exit" $L/style_queue_log.txt 2>/dev/null; do sleep 5; done
taskkill //PID $QPID //T //F >/dev/null 2>&1; echo "style_queue stopped $(date +%H:%M)"
[ -f $S/style_contrasts.pt ] || { echo "no contrasts; REFUSAL_QUEUE_DONE failed"; exit 1; }
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
CUDA_VISIBLE_DEVICES= $PY optimizer/lora/style_steer.py --out $S/refusal.pt --contrasts $S/style_contrasts.pt --traits refusal > $S/refusal_log.txt 2>&1
grep -E "held-out|picked|STYLE_DONE|Error" $S/refusal_log.txt
grep -q STYLE_DONE $S/refusal_log.txt || { echo "REFUSAL_QUEUE_DONE failed"; exit 1; }
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 60
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $S --ai-only results/evaluator_v2_20261014/ctx_v145 --tag refusal --strengths 1.0 --steer $S/refusal.pt > $S/refusal_gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $S/dev_answers_refusal_m1.jsonl > $S/refusal_judge_log.txt 2>&1
grep -E "total|gains|losses" $S/refusal_judge_log.txt
N=$(grep -oE "dev_answers_refusal_m1.jsonl: total [0-9]+" $S/refusal_judge_log.txt | grep -oE "[0-9]+$")
B=$(grep -oE "dev_answers_base.jsonl: total [0-9]+" $S/refusal_judge_log.txt | grep -oE "[0-9]+$")
echo "refusal steering $N vs base $B"
if [ -n "$N" ] && [ -n "$B" ] && [ "$N" -gt "$B" ]; then
  D=dist/submission_v168_refusal_steer_candidate
  CUDA_VISIBLE_DEVICES= $PY optimizer/make_v159.py $S/refusal.pt 1.0 --dst $D
  CUDA_VISIBLE_DEVICES= $PY optimizer/finalize_package.py $D 2>&1 | tail -3
  [ -f $D.zip ] && cp $D.zip dist/SUBMIT_NEXT_v168_refusal_steer.zip && echo "BUILT dist/SUBMIT_NEXT_v168_refusal_steer.zip"
fi
rm -f $L/BIG_RUNNING
echo "REFUSAL_QUEUE_DONE $(date +%H:%M)"
