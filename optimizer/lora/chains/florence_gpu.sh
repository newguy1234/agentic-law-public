#!/bin/bash
# Ollama must already be stopped for 90 s (GPU fault rule)
cd /c/Users/psypc2/Documents/GitHub/agentic-law
.venv/Scripts/python.exe optimizer/lora/cnn/florence_figures.py --device cuda --threads 8 --out results/lora/figure/florence.jsonl \
  --dirs data/eval_corpus/public_complete/clean,data/eval_corpus/dones_complete/dones_sources,data/eval_corpus/dones_complete/added,data/benchmarks/qasa/pdfs \
  >> results/lora/figure/florence_log.txt 2>&1
echo "FLORENCE_GPU_DONE exit $? $(date +%H:%M)" >> results/lora/figure/florence_log.txt
