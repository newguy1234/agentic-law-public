#!/bin/bash
# Offline all-day queue (20 Nov), started outside the Claude app so it survives the session ending. No network needed.
# RAGTruth steering at 0.5 / 0.25 / 1.0, round 2 steering, both judges, then v164 package + SUMMARY_20NOV.md.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe
L=results/lora
touch $L/BIG_RUNNING
$PY optimizer/lora/chains/keep_awake.py &
stop_ollama() {
  pid=$($PY -c "import json;print(json.load(open('results/olmo32b_speed_20261013/parallel_server.json',encoding='utf-8-sig'))['pid'])")
  taskkill //PID $pid //T //F >/dev/null 2>&1; echo "ollama $pid stopped $(date +%H:%M)"; sleep 90
}
start_ollama() {
  sleep 90
  powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
  for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && return 0; sleep 20; done
  echo "ollama did not start $(date +%H:%M)"; return 1
}
judge() { $PY optimizer/lora/judge_dev.py "$@" 2>&1 | grep -E "total|gains|losses|Error" ; }
echo "big queue start $(date +%H:%M)"
# drop half-written lines left by last night's stop
$PY - <<'P'
import json, pathlib
for f in ['results/lora/dev_answers_steer_rt_m0.5.jsonl', 'results/lora/dev_answers_steer_rt_m0.25.jsonl',
          'results/lora/dev_answers_steer_rt_m1.0.jsonl', 'results/lora/dev_answers_steer_r2cv_m0.5.jsonl']:
    p = pathlib.Path(f)
    if p.exists():
        keep = []
        for l in p.read_text(encoding='utf-8').splitlines():
            try: json.loads(l); keep.append(l)
            except Exception: print('dropped a partial line in', f)
        p.write_text(''.join(x + '\n' for x in keep), encoding='utf-8')
P

# 1. RAGTruth steering answers at 0.5, 0.25, 1.0 (AI questions, base v156 dev contexts)
stop_ollama
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $L --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_rt --strengths 0.5 0.25 1.0 \
  --steer $L/steer_rt.pt >> $L/rt_dev_gen_log.txt 2>&1
echo "rt answers exit $? $(date +%H:%M)"

# 2. round 2 steering answers (cross-fitted directions rebuilt on CPU last night)
sleep 30
$PY optimizer/lora/gen_dev.py --prompts $L/dev_prompts.jsonl --four-bit --skip-base --sets samples25 spiqaB60 scidqa60 \
  --out-dir $L --ai-only results/evaluator_v2_20261014/ctx_v145 --tag steer_r2cv --strengths 0.5 \
  --steer $L/steer_r2_no_scidqa60.pt@scidqa60 $L/steer_r2_no_samples25_spiqaB60.pt@samples25,spiqaB60 >> $L/round2/dev_gen_log.txt 2>&1
echo "round2 answers exit $? $(date +%H:%M)"

# 3. both judges
start_ollama
F="$L/dev_answers_base.jsonl $L/dev_answers_steer_cv_m0.5.jsonl $L/dev_answers_steer_rt_m0.25.jsonl $L/dev_answers_steer_rt_m0.5.jsonl $L/dev_answers_steer_rt_m1.0.jsonl $L/dev_answers_steer_r2cv_m0.5.jsonl"
judge $F > $L/big_judge_log.txt; cat $L/big_judge_log.txt
echo "ROUTED_DONE $(date +%H:%M)"
judge $F --strict > $L/big_judge_strict_log.txt; cat $L/big_judge_strict_log.txt
echo "STRICT_DONE $(date +%H:%M)"

# 4. package + summary (CPU)
CUDA_VISIBLE_DEVICES= $PY optimizer/lora/chains/big_finish.py
echo "BIG_DONE $(date +%H:%M)"
rm -f $L/BIG_RUNNING
