#!/bin/bash
# Resume after closing the laptop: round 2 (restartable) -> v160 title-lock A/B -> RAGTruth steering check.
cd /c/Users/psypc2/Documents/GitHub/agentic-law || exit 1
S=/c/Users/psypc2/Documents/GitHub/agentic-law/optimizer/lora/chains
# drop half-written last lines left by the pause
.venv/Scripts/python.exe -I - <<'P'
import json, pathlib
for f in ['results/lora/round2/dev_answers_round1_m0.5.jsonl', 'results/lora/dev_answers_steer_r2cv_m0.5.jsonl',
          'results/lora/titlelock/v156/dev_answers_base.jsonl', 'results/lora/titlelock/v160/dev_answers_base.jsonl',
          'results/lora/dev_answers_steer_rt_m0.5.jsonl']:
    p = pathlib.Path(f)
    if not p.exists(): continue
    good = []
    for l in p.read_text(encoding='utf-8').splitlines():
        try: json.loads(l); good.append(l)
        except Exception: print('dropped a partial line in', f)
    p.write_text(''.join(x + '\n' for x in good), encoding='utf-8')
P
echo "resume $(date +%H:%M)"
bash $S/round2_nowait.sh
bash $S/v160_ab.sh
bash $S/ragtruth_chain.sh
echo "NIGHT_DONE $(date +%H:%M)"
