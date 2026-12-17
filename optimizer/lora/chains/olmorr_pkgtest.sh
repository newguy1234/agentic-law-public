#!/bin/bash
# 27 Nov: after the A/B judge frees the GPU, test the v170 package's built-in OLMo rerank on samples25.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe; O=results/lora/olmorr
until grep -q OLMORR_AB_DONE $O/queue_log.txt 2>/dev/null; do sleep 30; done
PYTHONIOENCODING=utf-8 $PY optimizer/lora/olmorr_vote.py > $O/vote_log.txt 2>&1
echo "VOTE exit $? $(date +%H:%M)" >> $O/queue_log.txt
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90
$PY optimizer/lora/olmorr_pkg_test.py samples25 > $O/pkgtest/log.txt 2>&1
echo "PKGTEST exit $? $(date +%H:%M)" >> $O/queue_log.txt
