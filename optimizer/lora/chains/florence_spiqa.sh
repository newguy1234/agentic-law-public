#!/bin/bash
cd /c/Users/psypc2/Documents/GitHub/agentic-law
export CUDA_VISIBLE_DEVICES=
.venv/Scripts/python.exe optimizer/lora/cnn/florence_figures.py --dirs data/benchmarks/qasa/pdfs --out results/lora/figure/florence_spiqa.jsonl --threads 8 >> results/lora/figure/florence_spiqa_log.txt 2>&1
echo "FLORENCE_SPIQA_DONE exit $? $(date +%H:%M)" >> results/lora/figure/florence_spiqa_log.txt
