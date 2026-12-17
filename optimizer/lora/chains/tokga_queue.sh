#!/bin/bash
# 23 Nov: token-level GA against the refusal/short and sycophancy directions (optimizer/lora/token_ga.py), then AI dev
# answers with the best held-out block decoded to text, then the routed judge against v156. Runs after behav_queue.sh.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
T=$L/tokga
mkdir -p $T
UNTIL=${1:-21:30}
echo "token GA waiting for behaviour steering $(date +%H:%M)"
until grep -q BEHAV_QUEUE_DONE $L/behav_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "token GA start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
(cd optimizer/lora && $PY token_ga.py --smoke) >> $T/log.txt 2>&1
echo "smoke exit $? $(date +%H:%M)"
(cd optimizer/lora && $PY token_ga.py --until $UNTIL) >> $T/log.txt 2>&1
echo "search exit $? $(date +%H:%M)"
sleep 30
(cd optimizer/lora && $PY token_ga.py --gen) >> $T/log.txt 2>&1
echo "gen exit $? $(date +%H:%M)"
if grep -q TOKGA_GEN_DONE $T/log.txt; then
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
  $PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $T/dev_answers_tokga.jsonl > $T/judge_log.txt 2>&1
fi
{
  echo "# Token-level GA (written automatically $(date '+%d %b %H:%M'))"; echo '```'
  grep -aE "train / |^gen [0-9]+ |HELD|TOKGA_DONE|block:|Error|Traceback" $T/log.txt | tail -25
  [ -f $T/judge_log.txt ] && grep -E "total|gains|losses" $T/judge_log.txt
  echo '```'
} > $T/SUMMARY.md
cat $T/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "TOKGA_QUEUE_DONE $(date +%H:%M)"
