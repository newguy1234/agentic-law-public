#!/bin/bash
# 22-23 Nov night: prompt search scored on generated answers + routed judge (optimizer/lora/answer_search.py), all on
# the Ollama server (no torch). Starts after the prompt-variant test (ptry_queue.sh) has been judged.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
A=$L/asearch
mkdir -p $A
UNTIL=${1:-07:00}
echo "answer search waiting for the variant test $(date +%H:%M)"
until grep -q PTRY_QUEUE_DONE $L/ptry_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "answer search start $(date +%H:%M)"
if ! curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; then
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
fi
(cd optimizer/lora && $PY answer_search.py --smoke) >> $A/log.txt 2>&1
echo "smoke exit $? $(date +%H:%M)"
(cd optimizer/lora && $PY answer_search.py --until $UNTIL) >> $A/log.txt 2>&1
echo "search exit $? $(date +%H:%M)"
{
  echo "# Prompt search on generated answers (written automatically $(date '+%d %b %H:%M'))"
  echo; echo "Score = routed-judge correct on 40 mixed-verdict AI dev questions; winner must also gain >= 2 on the 95 held AI questions."; echo
  echo '```'; grep -aE "search / |^gen |HELD|ASEARCH_DONE|Error|Traceback" $A/log.txt | tail -30; echo '```'
} > $A/SUMMARY.md
cat $A/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "ASEARCH_QUEUE_DONE $(date +%H:%M)"
