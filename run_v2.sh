#!/usr/bin/env bash
# Run 2: evolve the harness prompt against the challenge's answer style.
#   1. finish the open-access corpus (OpenAlex; resumes, retried until it reports "Done:")
#   2. drop off-topic papers, tag anything untagged
#   3. evolve on style-matched synthetic dev questions; the 25 challenge samples are a held-out test
#      (never shown to the optimisers, leak-guarded), used once at the end to decide the submission prompt
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
mkdir -p results

for attempt in 1 2 3 4 5; do
  grep -q "^Done:" build_openalex.log 2>/dev/null && break
  echo "=== attempt $attempt $(date)" >> build_openalex.log
  $PY -u build_corpus.py --profile openalex >> build_openalex.log 2>&1
done

$PY -u -m scraper.maintain clean --db submission/papers.db >> results/maintain.log 2>&1
$PY -u -m scraper.maintain tag --db submission/papers.db >> results/maintain.log 2>&1

$PY -u -m optimizer.evolve --target olmo-3:7b-instruct --optimisers "qwen2.5:3b,phi4-mini,gemma3:4b,llama3.2:3b" \
  --data samples --pool 16 --dev 6 --pop 6 --children 4 --gens 3 \
  --seed-from results/olmo-3_7b-instruct_run1_short-answers/log.jsonl \
  > results/evolve_olmo-3_7b-instruct_v2.log 2>&1
