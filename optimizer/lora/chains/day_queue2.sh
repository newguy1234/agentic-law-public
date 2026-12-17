#!/bin/bash
# 20 Nov second queue (after day_queue.sh), runs to about 20:00: v163 contexts (CPU), strict-judge re-check of the
# lock variants, RAGTruth on v162 prompts, RAGTruth strengths on v161 prompts, v163 A/B. Never edit while running.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
T=results/lora/titlelock
stop_ollama() {
  pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
  taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
}
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  until curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null; do sleep 20; done
}
# v163 contexts on CPU once v162's are done (they can overlap the GPU queue)
until [ -s results/evaluator_v2_20261014/ctx_v162/title_lock_log.json ]; do sleep 60; done
CUDA_VISIBLE_DEVICES= $PY optimizer/lora/chains/ctx_v163.py > results/evaluator_v2_20261014/ctx_v163_log.txt 2>&1
echo "v163 contexts $(grep TITLE_LOCKS results/evaluator_v2_20261014/ctx_v163_log.txt) $(date +%H:%M)"
until grep -q DAY_DONE results/lora/day_log.txt 2>/dev/null; do sleep 60; done
echo "queue 2 start $(date +%H:%M)"

# 1. second judge (strict) on the lock variants; Ollama is normally still running after day_queue.sh
curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null || start_ollama
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v161.jsonl $T/ans_v162.jsonl --strict > $T/judge_strict_log.txt 2>&1
tail -9 $T/judge_strict_log.txt
echo "STRICT_DONE $(date +%H:%M)"

# 2. RAGTruth steering 0.5 on the v162 prompts
stop_ollama
mkdir -p $T/rt162
$PY optimizer/lora/gen_dev.py --prompts $T/prompts_v162.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $T/rt162 --ai-only results/evaluator_v2_20261014/ctx_v145 --tag rt --strengths 0.5 \
  --steer results/lora/steer_rt.pt >> $T/rt162_gen_log.txt 2>&1
echo "rt on v162 answers exit $? $(date +%H:%M)"

# 3. RAGTruth strengths 0.25 and 1.0 on the v161 prompts
$PY optimizer/lora/gen_dev.py --prompts $T/prompts_v161.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $T/rt161 --ai-only results/evaluator_v2_20261014/ctx_v145 --tag rt --strengths 0.25 1.0 \
  --steer results/lora/steer_rt.pt >> $T/rt161_gen_log.txt 2>&1
echo "rt on v161 sweep answers exit $? $(date +%H:%M)"

# 4. v163 (refill cap 36) answers
$PY optimizer/lora/lock_ab.py prep v163 2>&1 | grep -E "LOCK_PREP|Error"
for v in v156 v163; do
  mkdir -p $T/$v
  [ -s $T/gen_$v.jsonl ] || continue
  $PY optimizer/lora/gen_dev.py --prompts $T/gen_$v.jsonl --four-bit --out-dir $T/$v >> $T/gen_${v}_log.txt 2>&1
  echo "$v answers exit $? $(date +%H:%M)"; sleep 20
done
$PY optimizer/lora/lock_ab.py merge v163

# judge everything from steps 2-4
start_ollama
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v162.jsonl $T/rt162/dev_answers_rt_m0.5.jsonl > $T/judge_rt162_log.txt 2>&1
tail -9 $T/judge_rt162_log.txt
$PY optimizer/lora/judge_dev.py $T/ans_v161.jsonl $T/rt161/dev_answers_rt_m0.25.jsonl $T/rt161/dev_answers_rt_m0.5.jsonl \
  $T/rt161/dev_answers_rt_m1.0.jsonl > $T/judge_rt161_sweep_log.txt 2>&1
tail -12 $T/judge_rt161_sweep_log.txt
$PY optimizer/lora/judge_dev.py $T/ans_v156.jsonl $T/ans_v161.jsonl $T/ans_v162.jsonl $T/ans_v163.jsonl > $T/judge_v163_log.txt 2>&1
tail -12 $T/judge_v163_log.txt
echo "QUEUE2_DONE $(date +%H:%M)"
