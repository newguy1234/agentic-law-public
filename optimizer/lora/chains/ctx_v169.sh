#!/bin/bash
cd /c/Users/psypc2/Documents/GitHub/agentic-law
export PYTHONIOENCODING=utf-8
.venv/Scripts/python.exe optimizer/pkg_contexts.py dist/submission_v169_figlinks_candidate ctx_v169 samples25 spiqaB60 dones scidqa60 > results/evaluator_v2_20261014/ctx_v169_log.txt 2>&1
.venv/Scripts/python.exe optimizer/pkg_contexts.py dist/submission_v156_v153_tableskip_candidate ctx_v156 dones >> results/evaluator_v2_20261014/ctx_v169_log.txt 2>&1
echo "CTX_V169_DONE exit $? $(date +%H:%M)" >> results/evaluator_v2_20261014/ctx_v169_log.txt
