#!/bin/bash
# After prompt search round 2 (22 Nov night): activation-conditioned steering test (qsteer/cond_steer.py), margins
# only, about 2 h. Uses the prompt that would ship (round 2 / round 1 winner, else v156) and GCAD vectors if present.
# Started outside the Claude app so it survives the session ending. No network needed.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
Q=$L/qsteer
mkdir -p $Q
echo "conditioned steering waiting for round 2 $(date +%H:%M)"
until grep -q GA2_QUEUE_DONE $L/ga2_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "conditioned steering start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
[ -f $Q/pairs.jsonl ] && $PY -c "
import json,sys; p=sys.argv[1]; k=[]
for l in open(p,encoding='utf-8'):
    try: json.loads(l); k.append(l.rstrip('\n'))
    except Exception: print('dropped a partial line in', p)
open(p,'w',encoding='utf-8').write(''.join(x+'\n' for x in k))" $Q/pairs.jsonl
(cd optimizer/lora/qsteer && $PY cond_steer.py) >> $Q/cond_log.txt 2>&1
echo "cond exit $? $(date +%H:%M)"
{
  echo "# Activation-conditioned steering (written automatically $(date '+%d %b %H:%M'))"
  echo; echo "Teacher-forced margins only; a win still needs generated answers and the judge."; echo
  echo '```'; grep -aE "pairs|GCAD vectors|always-on|best policies|^  [a-z_0-9.]+ +(always|sig_)|HELD|COND_DONE|Error|error" $Q/cond_log.txt | tail -25; echo '```'
} > $Q/SUMMARY.md
cat $Q/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "COND_QUEUE_DONE $(date +%H:%M)"
