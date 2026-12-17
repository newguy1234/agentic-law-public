#!/bin/bash
# 28 Nov: v172 = v171 + flat-text reference/acknowledgment retag. Contexts now (CPU, alongside v171's chain); GPU
# answers only after v171's chain has finished (V171_DONE), then the vote.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe; O=results/lora/v172
$PY optimizer/lora/v172_test.py ctx > $O/ctx_log.txt 2>&1; echo "ctx exit $? $(date +%H:%M)" >> $O/queue_log.txt
$PY optimizer/lora/v172_test.py prompts > $O/prompts_log.txt 2>&1; echo "prompts exit $? $(date +%H:%M)" >> $O/queue_log.txt
until grep -q V171_DONE results/lora/v171/queue_log.txt 2>/dev/null; do sleep 30; done
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90
$PY optimizer/lora/gen_dev.py --prompts $O/gen.jsonl --four-bit --out-dir $O > $O/gen_log.txt 2>&1
echo "gen exit $? $(date +%H:%M)" >> $O/queue_log.txt
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/v172_test.py judge > $O/judge_log.txt 2>&1
echo "V172_DONE $(date +%H:%M)" >> $O/queue_log.txt
