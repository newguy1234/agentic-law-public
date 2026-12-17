#!/bin/bash
# Restart (22 Nov morning) of the overnight queue: stops the search 3 min after start, started outside the Claude app so it survives the session ending. No network needed.
# Activation-scored genetic search over the AI system prompt (prompt_ga.py) until 03:30; if the best prompt beats
# the current one on held-out pairs it answers every AI dev question; then Ollama judges it against base.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
G=$L/prompt_ga
mkdir -p $G
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && return 0; sleep 20; done
  echo "ollama did not start $(date +%H:%M)"; return 1
}
echo "ga queue start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1 && sleep 90  # never torch on CUDA right after Ollama
# drop a half-written last line if a previous run stopped mid-write
for f in $G/scores.jsonl $G/dev_answers_ga_best.jsonl; do
  [ -f $f ] && $PY -c "
import json,sys; p=sys.argv[1]; k=[]
for l in open(p,encoding='utf-8'):
    try: json.loads(l); k.append(l.rstrip('\n'))
    except Exception: print('dropped a partial line in', p)
open(p,'w',encoding='utf-8').write(''.join(x+'\n' for x in k))" $f
done
(cd optimizer/lora && $PY prompt_ga.py --until $(date -d "+3 min" +%H:%M)) >> $G/ga_log.txt 2>&1
echo "ga exit $? $(date +%H:%M)"
if [ -f $G/dev_answers_ga_best.jsonl ] && grep -q GEN_DONE $G/ga_log.txt; then
  start_ollama
  $PY optimizer/lora/judge_dev.py $L/dev_answers_base.jsonl $G/dev_answers_ga_best.jsonl > $G/judge_log.txt 2>&1
  echo "judge exit $? $(date +%H:%M)"
fi
{
  echo "# Prompt GA results (written automatically $(date '+%d %b %H:%M'))"
  echo
  echo "Search log tail:"; echo '```'; grep -E "pairs:|^gen |HELD|GA_DONE|GEN_DONE|Error|error" $G/ga_log.txt | tail -25; echo '```'
  echo
  echo "Dev judge (routed; base = v156 answers):"; echo '```'
  [ -f $G/judge_log.txt ] && grep -E "total|gains|losses|Error" $G/judge_log.txt || echo "not run (best prompt did not beat base on held-out pairs, or generation did not finish)"
  echo '```'
} > $G/SUMMARY.md
cat $G/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "GA_QUEUE_DONE $(date +%H:%M)"
