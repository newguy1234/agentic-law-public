"""STaR-style refinement round for the steering direction (training questions only, dev stays clean).

The steered model answers training questions the base model got wrong (STaR candidates) and some it got right.
The judge then finds what steering fixed and what it broke; each becomes a new right/wrong pair on the same prompt
(fixed: steered answer right, base answer wrong; broken: base answer right, steered answer wrong), so the next
direction learns from the steered model's own successes and failures.

    python steer_round.py prompts results/lora/round2/prompts.jsonl [n_wrong n_right]
    python gen_dev.py --prompts results/lora/round2/prompts.jsonl --four-bit --skip-base --out-dir results/lora/round2 \
        --steer results/lora/steer_star.pt --tag round1 --strengths 0.5
    python steer_round.py pairs results/lora/round2/dev_answers_round1_m0.5.jsonl results/lora/round2/pairs.jsonl
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
L = ROOT / 'results/lora'


def load(path):
    return {json.loads(l)['id']: json.loads(l) for l in open(path, encoding='utf-8')}


def eligible(r):  # same filter as star_targets.py: reference well supported by the context, prompt fits
    return float(r['support']) >= 0.75 and 8 <= len(r['answer'].split()) <= 200 and len(r['messages'][1]['content']) <= 40000


def prompts(out, n_wrong=96, n_right=48):
    raw = load(L / 'train_raw.jsonl')
    base = load(L / 'self/dev_answers_base.jsonl')
    right = set(load(L / 'train_self.jsonl'))
    wrong = [i for i in raw if i in base and i not in right and eligible(raw[i])]
    good = [i for i in raw if i in base and i in right and eligible(raw[i])]
    rng = random.Random(11)
    pick = rng.sample(wrong, min(int(n_wrong), len(wrong))) + rng.sample(good, min(int(n_right), len(good)))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        for i in pick:
            f.write(json.dumps(dict(id=i, set='train', messages=raw[i]['messages'], max_new_tokens=800,
                                    base_correct=i in right), ensure_ascii=False) + '\n')
    print(f'{len(pick)} prompts ({min(int(n_wrong), len(wrong))} base-wrong of {len(wrong)}, '
          f'{min(int(n_right), len(good))} base-right of {len(good)}) -> {out}')


def pairs(steered, out):
    import binary_judge as bj
    bj.VERDICTS = bj.ev.Store(L / 'self/verdicts.jsonl')
    raw = load(L / 'train_raw.jsonl')
    base = load(L / 'self/dev_answers_base.jsonl')
    right = set(load(L / 'train_self.jsonl'))
    count = dict(fixed=0, broken=0, still_wrong=0, still_right=0)
    with open(out, 'w', encoding='utf-8') as f:
        for i, s in load(steered).items():
            r = raw[i]
            ok = bool(s['answer'].strip()) and bool(bj.grade_routed(r['question'], r['answer'], s['answer'], 'AI').get('correct'))
            was = i in right
            if ok and not was:
                count['fixed'] += 1
                good, bad = s['answer'], base[i]['answer']
            elif was and not ok:
                count['broken'] += 1
                good, bad = base[i]['answer'], s['answer']
            else:
                count['still_right' if ok else 'still_wrong'] += 1
                continue
            f.write(json.dumps(dict(id=i, set='round2', messages=r['messages'], good=good, bad=bad), ensure_ascii=False) + '\n')
    print('ROUND_PAIRS', count, '->', out, flush=True)


if __name__ == '__main__':
    {'prompts': prompts, 'pairs': pairs}[sys.argv[1]](*sys.argv[2:])
