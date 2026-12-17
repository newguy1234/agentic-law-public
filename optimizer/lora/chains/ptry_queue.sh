#!/bin/bash
# 22 Nov afternoon: generate-and-judge test of AI prompt variants (optimizer/lora/prompt_try.py), replacing prompt
# search round 2 (its margin score picked generation losers twice). Answers first (one model load), then the judge.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
P=$L/ptry
mkdir -p $P
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "ptry start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
(cd optimizer/lora && $PY prompt_try.py "$@") >> $P/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
F=""; for n in "$@"; do F="$F $P/dev_answers_$n.jsonl"; done
[ -z "$F" ] && F=$(ls $P/dev_answers_*.jsonl)
$PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $F > $P/judge_log.txt 2>&1
echo "judge exit $? $(date +%H:%M)"
grep -E "total|gains|losses|Error" $P/judge_log.txt
rm -f $L/BIG_RUNNING
echo "PTRY_QUEUE_DONE $(date +%H:%M)"
