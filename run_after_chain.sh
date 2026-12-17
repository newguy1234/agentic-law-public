#!/usr/bin/env bash
# Runs after run_chain.sh (run 3) has finished, so memory is free:
#   1) retrieval benchmark (embedder x reranker x tag boost, real questions only)
#   2) re-index the shipped knowledge base: paragraphs + paragraph tags + winning models
#   3) repackage dist/submission.zip (run 3 prompt + new index)   4) offline end-to-end test of the package
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
FILTER='warn|Loading weights|Batches|it/s\]|developer mode|symlink|pymupdf_layout'

until grep -q "chain finished" results/run_chain.log 2>/dev/null || grep -q "failed" results/run_chain.log 2>/dev/null; do sleep 120; done

$PY -u -m optimizer.retrieval_benchmark 2>&1 | grep -v -i -E "$FILTER" > results/retrieval_benchmark.log
[ -f results/retrieval_benchmark.json ] || { echo "benchmark failed"; exit 1; }

$PY -u -m scraper.reindex 2>&1 | grep -v -i -E "$FILTER" > results/reindex.log
grep -q "^re-indexed:" results/reindex.log || { echo "re-index failed"; exit 1; }

$PY make_submission.py > results/make_submission_final.log 2>&1
SP="C:/Users/psypc2/AppData/Local/Temp/claude/C--Users-psypc2-PycharmProjects-Agentic-is-Law/9e136e15-1012-44f8-81d5-b5f04c599198/scratchpad"
(cd "$SP" && $OLDPWD/$PY -u offline_test.py 2>&1 | grep -v -i -E "$FILTER" > "$OLDPWD/results/offline_package_test_final.log")
echo "after-chain finished $(date)"
