#!/bin/bash
# Runs after ga_queue.sh (21-22 Nov): waits for GA_QUEUE_DONE, then GCAD gated attention steering (gcad.py) built
# from the prompt search's winner (or v156's prompt), scored on held-out pairs, and if it wins, dev answers + judge.
# Started outside the Claude app so it survives the session ending. No network needed.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
C=$L/gcad
mkdir -p $C
echo "gcad queue waiting for the prompt search $(date +%H:%M)"
until grep -q GA_QUEUE_DONE $L/prompt_ga_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && return 0; sleep 20; done
  echo "ollama did not start $(date +%H:%M)"; return 1
}
echo "gcad start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
[ -f $C/dev_answers_gcad.jsonl ] && $PY -c "
import json,sys; p=sys.argv[1]; k=[]
for l in open(p,encoding='utf-8'):
    try: json.loads(l); k.append(l.rstrip('\n'))
    except Exception: print('dropped a partial line in', p)
open(p,'w',encoding='utf-8').write(''.join(x+'\n' for x in k))" $C/dev_answers_gcad.jsonl
(cd optimizer/lora && $PY gcad.py) >> $C/gcad_log.txt 2>&1
echo "gcad exit $? $(date +%H:%M)"
F="$L/dev_answers_base.jsonl"
[ -f $L/prompt_ga/dev_answers_ga_best.jsonl ] && grep -q GEN_DONE $L/prompt_ga/ga_log.txt && F="$F $L/prompt_ga/dev_answers_ga_best.jsonl"
if [ -f $C/dev_answers_gcad.jsonl ] && grep -q GEN_DONE $C/gcad_log.txt; then
  start_ollama
  $PY optimizer/lora/judge_dev.py $F $C/dev_answers_gcad.jsonl > $C/judge_log.txt 2>&1
  echo "judge exit $? $(date +%H:%M)"
fi
{
  echo "# GCAD gated attention steering results (written automatically $(date '+%d %b %H:%M'))"
  echo
  echo '```'; grep -aE "positive prompt|extracted|delta norms|^train c|^held c|GCAD_SCORED|GEN_DONE|Error|error" $C/gcad_log.txt | tail -20; echo '```'
  echo
  echo "Dev judge (routed; base = v156 answers):"; echo '```'
  [ -f $C/judge_log.txt ] && grep -E "total|gains|losses|Error" $C/judge_log.txt || echo "not run (steering did not beat c=0 on held-out pairs, or generation did not finish)"
  echo '```'
} > $C/SUMMARY.md
cat $C/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "GCAD_QUEUE_DONE $(date +%H:%M)"
