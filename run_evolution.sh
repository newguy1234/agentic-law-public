#!/usr/bin/env bash
# Evolve the harness prompt for each local target model, one after another (they share the CPU).
# OLMo runs first: it is the closest proxy to the real Olmo-3.1-32B target and the only run that may
# update submission/system_prompt.txt. The other two are for comparison.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
OLLAMA="/c/Users/psypc2/AppData/Local/Programs/Ollama/ollama.exe"
OPTIMISERS="qwen2.5:3b,phi4-mini,gemma3:4b,llama3.2:3b"
mkdir -p results

# make sure the Ollama server is up (e.g. after a restart) and every model is present
"$OLLAMA" list > /dev/null 2>&1 || { "$OLLAMA" serve > /dev/null 2>&1 & sleep 10; }
for m in qwen2.5:3b phi4-mini gemma3:4b llama3.2:3b qwen2.5:1.5b olmo-3:7b-instruct; do
  until "$OLLAMA" list | grep -q "^$m"; do sleep 30; done
done

.venv/Scripts/python.exe -u -m optimizer.evolve --target olmo-3:7b-instruct --optimisers "$OPTIMISERS" \
  --gens 6 --children 5 --dev 10 > results/evolve_olmo-3_7b-instruct.log 2>&1

.venv/Scripts/python.exe -u -m optimizer.evolve --target qwen2.5:1.5b --optimisers "$OPTIMISERS" \
  --no-write-submission > results/evolve_qwen2.5_1.5b.log 2>&1

.venv/Scripts/python.exe -u -m optimizer.evolve --target llama3.2:3b --optimisers "$OPTIMISERS" \
  --no-write-submission > results/evolve_llama3.2_3b.log 2>&1
