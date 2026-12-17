#!/bin/bash
# v160 title-lock dev A/B (restartable: gen_dev skips finished ids). Stops Ollama first; leaves it running at the end.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
T=results/lora/titlelock
[ -s $T/gen_v160.jsonl ] || $PY optimizer/lora/lock_ab.py prep 2>&1 | grep -E "LOCK_PREP|Error"
pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
for v in v156 v160; do
  [ -s $T/gen_$v.jsonl ] || continue
  $PY optimizer/lora/gen_dev.py --prompts $T/gen_$v.jsonl --four-bit --out-dir $T/$v >> $T/gen_${v}_log.txt 2>&1
  echo "$v answers exit $? $(date +%H:%M)"
  sleep 20
done
$PY optimizer/lora/lock_ab.py merge
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v160.jsonl > $T/judge_log.txt 2>&1
tail -6 $T/judge_log.txt
echo "V160_DONE $(date +%H:%M)"
