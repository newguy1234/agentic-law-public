#!/usr/bin/env bash
# Run 3: the fast evolution of the harness prompt.
#   Speed-ups: OLMo on the integrated GPU (Vulkan) with models kept loaded; children generated per
#   generation before scoring (fewer model swaps); racing (children trailing their parent after 2
#   questions are dropped); multi-fidelity (generations 1-2 scored with qwen2.5:3b, 3-4 and the final
#   test with OLMo); 350-token answers during evolution.
#   The 25 challenge samples stay a held-out test (leak-guarded), used once at the end.
cd "$(dirname "$0")"
export PYTHONIOENCODING=utf-8
PY=.venv/Scripts/python.exe
mkdir -p results

# Ollama with the iGPU enabled; started here if it is not running (e.g. after a reboot).
if ! curl -s --max-time 5 http://localhost:11434/api/version > /dev/null; then
  powershell -NoProfile -Command '
    $env:OLLAMA_VULKAN = "1"; $env:OLLAMA_IGPU_ENABLE = "1"; $env:OLLAMA_KEEP_ALIVE = "-1"
    $env:OLLAMA_NUM_PARALLEL = "1"; $env:OLLAMA_MAX_LOADED_MODELS = "1"
    Start-Process -FilePath "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe" -ArgumentList "serve" -WindowStyle Hidden `
      -RedirectStandardError "results\ollama_vulkan.log" -RedirectStandardOutput "results\ollama_vulkan.log.out"'
  sleep 15
fi

$PY -u -m optimizer.evolve --target olmo-3:7b-instruct --optimisers "qwen2.5:3b,phi4-mini,gemma3:4b,llama3.2:3b" \
  --data samples --pool 16 --dev 6 --pop 6 --children 5 --gens 4 \
  --proxy-target qwen2.5:3b --proxy-gens 2 --race 2 --race-margin 0.05 --answer-tokens 350 --workers 1 \
  --seed-from results/olmo-3_7b-instruct_run1_short-answers/log.jsonl \
  > results/evolve_olmo-3_7b-instruct_v3.log 2>&1
