#!/bin/bash
# 23 Nov night: one steering direction against refusing ("the paper does not state ...") and against lying (an invented
# claim inserted, or a number changed), from style-only edits of judged-correct training answers (style_steer.py),
# steered on answer tokens at strength 1.0; routed judge vs v156; builds v168 if it beats v156 on dev.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
S=$L/style
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "honest start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 60
$PY optimizer/lora/style_steer.py --n 48 --compute refusal,lie_ins,lie_num --traits refusal,lie_ins,lie_num \
  --out $S/honest.pt > $S/honest_log.txt 2>&1
grep -E "held-out|picked|STYLE_DONE|Error" $S/honest_log.txt
grep -q STYLE_DONE $S/honest_log.txt || { rm -f $L/BIG_RUNNING; echo "HONEST_QUEUE_DONE failed"; exit 1; }
sleep 30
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
