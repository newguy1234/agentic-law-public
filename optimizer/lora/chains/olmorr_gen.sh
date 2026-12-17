#!/bin/bash
# 27 Nov: OLMo reader-reranker A/B. Answers for the 187 changed contexts + baseline answers for the 16 whose v156
# rebuild drifted from dev_prompts.jsonl; then judge (routed) both merged files.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
export PYTHONIOENCODING=utf-8 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/Scripts/python.exe; O=results/lora/olmorr
$PY optimizer/lora/chains/keep_awake.py &
taskkill //IM ollama.exe //T //F >/dev/null 2>&1; sleep 90
$PY optimizer/lora/gen_dev.py --prompts $O/gen_base.jsonl --four-bit --out-dir $O/base > $O/gen_base_log.txt 2>&1
echo "gen base exit $? $(date +%H:%M)" >> $O/queue_log.txt
$PY optimizer/lora/gen_dev.py --prompts $O/gen_new.jsonl --four-bit --out-dir $O/new > $O/gen_new_log.txt 2>&1
echo "gen new exit $? $(date +%H:%M)" >> $O/queue_log.txt
$PY - <<'PYEOF'
import json
O='results/lora/olmorr/'
ld=lambda f:{json.loads(l)['id']:json.loads(l) for l in open(f,encoding='utf-8')}
base=ld('results/lora/dev_answers_base.jsonl'); base.update(ld(O+'base/dev_answers_base.jsonl'))
new=dict(base); new.update(ld(O+'new/dev_answers_base.jsonl'))
for name,dd in (('ab_base',base),('ab_new',new)):
    with open(O+name+'.jsonl','w',encoding='utf-8') as f:
        for r in dd.values(): f.write(json.dumps(r,ensure_ascii=False)+'\n')
print('merged',len(base),len(new))
PYEOF
sleep 90
powershell -NoProfile -ExecutionPolicy Bypass -File ./start_olmo32b_fast.ps1 > /dev/null 2>&1 < /dev/null
for i in $(seq 1 60); do curl -s --max-time 5 http://127.0.0.1:11435/api/version >/dev/null && break; sleep 20; done
$PY optimizer/lora/judge_dev.py $O/ab_base.jsonl $O/ab_new.jsonl > $O/judge_log.txt 2>&1
echo "OLMORR_AB_DONE $(date +%H:%M)" >> $O/queue_log.txt
