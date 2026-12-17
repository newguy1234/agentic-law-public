#!/bin/bash
# 22 Nov, after GCAD: round 2 of the prompt search (prompt_ga2.py: model-written sentences guided by the direction
# words, context-description sentences) until 19:30; if it beats both v156's prompt and round 1's best on held-out
# pairs it answers every AI dev question, Ollama judges it, and v168 is built and zipped (not uploaded).
# Started outside the Claude app so it survives the session ending. No network needed.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
G=$L/prompt_ga2
mkdir -p $G
echo "round 2 waiting for GCAD $(date +%H:%M)"
until grep -q GCAD_QUEUE_DONE $L/gcad_queue_log.txt 2>/dev/null; do sleep 60; done
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && return 0; sleep 20; done
  echo "ollama did not start $(date +%H:%M)"; return 1
}
echo "round 2 start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
for f in $G/scores.jsonl $G/dev_answers_ga2_best.jsonl; do
  [ -f $f ] && $PY -c "
import json,sys; p=sys.argv[1]; k=[]
for l in open(p,encoding='utf-8'):
    try: json.loads(l); k.append(l.rstrip('\n'))
    except Exception: print('dropped a partial line in', p)
open(p,'w',encoding='utf-8').write(''.join(x+'\n' for x in k))" $f
done
(cd optimizer/lora && $PY prompt_ga2.py --smoke) >> $G/ga2_log.txt 2>&1
echo "smoke exit $? $(date +%H:%M)"
(cd optimizer/lora && $PY prompt_ga2.py --until 23:30) >> $G/ga2_log.txt 2>&1
echo "round 2 exit $? $(date +%H:%M)"
if [ -f $G/dev_answers_ga2_best.jsonl ] && grep -q GEN_DONE $G/ga2_log.txt; then
  F="$L/dev_answers_base.jsonl"
  [ -f $L/prompt_ga/dev_answers_ga_best.jsonl ] && grep -q GEN_DONE $L/prompt_ga/ga_log.txt && F="$F $L/prompt_ga/dev_answers_ga_best.jsonl"
  start_ollama
  $PY optimizer/lora/judge_dev.py $F $G/dev_answers_ga2_best.jsonl > $G/judge_log.txt 2>&1
  echo "judge exit $? $(date +%H:%M)"
  export CUDA_VISIBLE_DEVICES=""
  D=dist/submission_v168_ga2_prompt_candidate
  { $PY optimizer/make_v166.py --result $G/result.json --dst $D --version v168 &&
    $PY optimizer/check_v166.py $D dist/submission_v156_v153_tableskip_candidate $G/result.json | tail -2 &&
    $PY optimizer/finalize_package.py $D | tail -2; } > $G/build_log.txt 2>&1
fi
{
  echo "# Prompt search round 2 results (written automatically $(date '+%d %b %H:%M'))"
  echo
  echo '```'; grep -aE "pairs:|direction words|smoke|written:|^gen |HELD|GA2_DONE|GEN_DONE|Error|error" $G/ga2_log.txt | tail -30; echo '```'
  echo
  echo "Written sentences kept: $(grep -c '"kept": "' $G/written.jsonl 2>/dev/null) of $(wc -l < $G/written.jsonl 2>/dev/null)"
  echo; echo "Dev judge (routed; base = v156 answers):"; echo '```'
  [ -f $G/judge_log.txt ] && grep -E "total|gains|losses|Error" $G/judge_log.txt || echo "not run (round 2 did not beat both base and round 1 on held-out pairs, or generation did not finish)"
  echo '```'
  [ -f $G/build_log.txt ] && { echo; echo "v168 build:"; echo '```'; cat $G/build_log.txt; echo '```'; }
} > $G/SUMMARY.md
cat $G/SUMMARY.md
rm -f $L/BIG_RUNNING
echo "GA2_QUEUE_DONE $(date +%H:%M)"
