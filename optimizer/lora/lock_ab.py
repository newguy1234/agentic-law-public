"""Exact local A/B of the v160 title lock against v156 on the AI dev sets (samples25, scidqa60, spiqaB60).

prep: export the requests both packages send (stored contexts ctx_v156 / ctx_v160, no generation) and list what
      must be generated: questions whose v160 request differs (both sides), skipping v156 requests that equal the
      base dev request (its answer in results/lora/dev_answers_base.jsonl is reused).
merge: full answer files for judge_dev.py; unchanged questions carry the same answer on both sides.

    python optimizer/lora/lock_ab.py prep
    python optimizer/lora/gen_dev.py --prompts results/lora/titlelock/gen_v156.jsonl --four-bit --out-dir results/lora/titlelock/v156
    python optimizer/lora/gen_dev.py --prompts results/lora/titlelock/gen_v160.jsonl --four-bit --out-dir results/lora/titlelock/v160
    python optimizer/lora/lock_ab.py merge
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
T = ROOT / 'results/lora/titlelock'
SETS = ('samples25', 'scidqa60', 'spiqaB60')
PKG = dict(v156='dist/submission_v156_v153_tableskip_candidate', v160='dist/submission_v160_titlelock_candidate',
           v161='dist/submission_v161_titlelock_noprune_candidate',
           v162='dist/submission_v162_titlelock_refill_candidate',
           v163='dist/submission_v163_titlelock_refill36_candidate')
B = sys.argv[2] if len(sys.argv) > 2 else 'v160'  # the lock variant tested against v156


def load(path):
    return {json.loads(l)['id']: json.loads(l) for l in open(path, encoding='utf-8')}


def prep():
    T.mkdir(parents=True, exist_ok=True)
    for v in ('v156', B):
        if (T / f'prompts_{v}.jsonl').exists():
            continue
        pkg = PKG[v]
        subprocess.run([sys.executable, str(ROOT / 'optimizer/lora/export_dev_prompts.py'), str(ROOT / pkg),
                        f'ctx_{v}', str(T / f'prompts_{v}.jsonl')], check=True, cwd=ROOT)
    p156, p160 = load(T / 'prompts_v156.jsonl'), load(T / f'prompts_{B}.jsonl')
    dev = load(ROOT / 'results/lora/dev_prompts.jsonl')
    changed = [i for i in p160 if p160[i]['set'] in SETS and p160[i]['messages'] != p156[i]['messages']]
    need156 = [i for i in changed if dev.get(i, {}).get('messages') != p156[i]['messages']]
    for name, ids, src in (('gen_v156', need156, p156), (f'gen_{B}', changed, p160)):
        with open(T / f'{name}.jsonl', 'w', encoding='utf-8') as f:
            for i in ids:
                f.write(json.dumps(src[i], ensure_ascii=False) + '\n')
    by_set = {s: sum(p160[i]['set'] == s for i in changed) for s in SETS}
    print(f'LOCK_PREP changed requests {len(changed)} {by_set}; v156 answers to generate {len(need156)}', flush=True)


def merge():
    base = load(ROOT / 'results/lora/dev_answers_base.jsonl')
    p160 = load(T / f'prompts_{B}.jsonl')
    g156 = load(T / 'v156/dev_answers_base.jsonl') if (T / 'v156/dev_answers_base.jsonl').exists() else {}
    g160 = load(T / f'{B}/dev_answers_base.jsonl')
    ids = [i for i in p160 if p160[i]['set'] in SETS]
    a156 = {i: g156.get(i) or base[i] for i in ids}
    a160 = {i: g160.get(i) or a156[i] for i in ids}
    for name, ans in (('ans_v156', a156), (f'ans_{B}', a160)):
        with open(T / f'{name}.jsonl', 'w', encoding='utf-8') as f:
            for i in ids:
                f.write(json.dumps(ans[i], ensure_ascii=False) + '\n')
    print(f'LOCK_MERGE {len(ids)} questions, {len(g160)} with a {B}-specific answer', flush=True)


if __name__ == '__main__':
    {'prep': prep, 'merge': merge}[sys.argv[1]]()
