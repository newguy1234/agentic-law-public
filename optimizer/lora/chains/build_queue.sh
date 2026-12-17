#!/bin/bash
# Night of 21-22 Nov: builds the upload candidates as soon as each search finishes (CPU only; no GPU, no network).
# v166 (searched AI prompt) after GA_QUEUE_DONE if the prompt won on held-out pairs; v167 (GCAD steering) after
# GCAD_QUEUE_DONE if steering won. Each build gets the differential prompt check (v166) and preflight + zip.
# Building is not uploading: which zip goes up is decided from results/lora/BUILDS.md and the dev judge summaries.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES=""
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
B=$L/BUILDS.md
echo "# Builds after the night runs (written automatically)" > $B
echo "build queue waiting for the prompt search $(date +%H:%M)"
until grep -q GA_QUEUE_DONE $L/prompt_ga_queue_log.txt 2>/dev/null; do sleep 60; done
echo "prompt search done $(date +%H:%M)"
{
  echo; echo "## v166 (searched AI prompt) $(date '+%d %b %H:%M')"; echo '```'
  if $PY optimizer/make_v166.py 2>&1; then
    $PY optimizer/check_v166.py dist/submission_v166_ga_prompt_candidate dist/submission_v156_v153_tableskip_candidate \
      $L/prompt_ga/result.json 2>&1 | tail -3
    $PY optimizer/finalize_package.py dist/submission_v166_ga_prompt_candidate 2>&1 | tail -2
  fi
  echo '```'
} >> $B 2>&1
echo "waiting for GCAD $(date +%H:%M)"
until grep -q GCAD_QUEUE_DONE $L/gcad_queue_log.txt 2>/dev/null; do sleep 60; done
{
  echo; echo "## v167 (GCAD steering) $(date '+%d %b %H:%M')"; echo '```'
  if $PY optimizer/make_v167.py 2>&1; then
    $PY optimizer/finalize_package.py dist/submission_v167_gcad_candidate 2>&1 | tail -2
  fi
  echo '```'
} >> $B 2>&1
cat $B
echo "BUILD_QUEUE_DONE $(date +%H:%M)"
