#!/bin/bash
# 24 Nov: last-prompt-position states for the gate probe (gate_probe.py states), then the probe (CPU).
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=/c/Users/psypc2/Documents/GitHub/agentic-law/.venv/Scripts/python.exe
L=results/lora
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
echo "gate start $(date +%H:%M)"
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90  # never torch on CUDA right after Ollama
$PY optimizer/lora/gate_probe.py states > $L/style/gate_states_log.txt 2>&1
echo "states exit $? $(date +%H:%M)"
CUDA_VISIBLE_DEVICES= $PY optimizer/lora/gate_probe.py train > $L/style/gate_train_log.txt 2>&1
grep -E "train |gate layer|GATE_DONE|Error" $L/style/gate_train_log.txt
rm -f $L/BIG_RUNNING
echo "GATE_QUEUE_DONE $(date +%H:%M)"
