#!/usr/bin/env bash
# After the baseline zip: 1) strategy study (measured playbook)  2) smoke test of the fast loop
# 3) run 3 (fast evolution)  4) repackage with the new prompt + playbook as dist/submission.zip
# (the baseline stays in dist/submission_baseline_run1prompt.zip). Each step only runs if the previous passed.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
FILTER='warn|Loading weights|Batches|it/s\]|developer mode|symlink'

$PY -u -m optimizer.strategy_study 2>&1 | grep -v -i -E "$FILTER" > results/strategy_study.log
[ -f submission/routing.json ] || { echo "strategy study failed"; exit 1; }

rm -rf results/olmo-3_7b-instruct
$PY -u -m optimizer.evolve --target olmo-3:7b-instruct --proxy-target qwen2.5:3b --proxy-gens 1 \
  --optimisers qwen2.5:3b,gemma3:4b --data samples --pool 16 --dev 2 --pop 3 --children 2 --gens 2 --race 1 \
  --test-limit 1 --no-write-submission 2>&1 | grep -v -i -E "$FILTER" > results/smoke_fast.log
rm -rf results/olmo-3_7b-instruct
if ! grep -q "Held-out test set" results/smoke_fast.log || grep -q "Traceback" results/smoke_fast.log; then
  echo "smoke test failed"; exit 1
fi

bash run_v3.sh
$PY make_submission.py > results/make_submission_run3.log 2>&1
echo "chain finished $(date)"
