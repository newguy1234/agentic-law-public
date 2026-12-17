#!/usr/bin/env bash
# Full pipeline, in order. Corpus builds resume where they left off and are retried until they
# report "Done:" (a crash on one bad PDF puts that paper on a skip list); later steps use the
# finished corpora.
#   1. challenge research corpus (shipped, full text only, tagged at ingest)
#   2. prompt-engineering corpus (not shipped, full text only, tagged at ingest)
#   3. drop off-topic papers and tag anything still untagged (tags are saved in the DB files)
#   4. retrain the RL search policy (DEEP_SEARCH) + decide on reranking, on the final corpus
#   5. evolve the harness prompt (writes submission/system_prompt.txt if it wins on held-out questions)
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
mkdir -p results

build() {  # build <profile> <log>
  for attempt in 1 2 3 4 5; do
    echo "=== attempt $attempt $(date)" >> "$2"
    $PY -u build_corpus.py --profile "$1" >> "$2" 2>&1
    grep -q "^Done:" "$2" && return 0
    sleep 30
  done
  echo "!!! $1 corpus did not finish after 5 attempts; continuing with what was built" >> "$2"
}

build challenge build_corpus.log
build prompting build_prompt_corpus.log

for db in submission/papers.db data/prompt_corpus.db; do
  $PY -u -m scraper.maintain clean --db "$db" >> results/maintain.log 2>&1
  $PY -u -m scraper.maintain tag --db "$db" >> results/maintain.log 2>&1
done

$PY -u -m optimizer.train_search_rl --iterations 400 > results/train_search_rl_final.log 2>&1

bash run_evolution.sh
