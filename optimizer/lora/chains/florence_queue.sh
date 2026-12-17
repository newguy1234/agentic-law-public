#!/bin/bash
cd /c/Users/psypc2/Documents/GitHub/agentic-law
export CUDA_VISIBLE_DEVICES=
.venv/Scripts/python.exe optimizer/lora/cnn/florence_figures.py >> results/lora/figure/florence_log.txt 2>&1
echo "FLORENCE_QUEUE_DONE exit $? $(date +%H:%M)" >> results/lora/figure/florence_log.txt
