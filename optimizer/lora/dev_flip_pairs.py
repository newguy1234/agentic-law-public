"""Contrastive pairs from past package versions: AI dev questions that some versions (v100-v199) answered right and
others wrong. Each pair puts a judged-right and a judged-wrong answer after the same prompt (the current dev prompt
from dev_prompts.jsonl), up to --per-question pairs per question, newest versions first.

These are dev questions: steer_vector.py --fold builds directions without a set's pairs so that set is evaluated
on a direction that never saw it.

    python dev_flip_pairs.py results/lora/dev_prompts.jsonl results/lora/dev_flip_pairs.jsonl
"""
import glob
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(prompts, out, per_question=2):
    rows = {json.loads(l)['id']: json.loads(l) for l in open(prompts, encoding='utf-8')}
    data = {}
    for s in ('samples25', 'scidqa60', 'spiqaB60'):
        for f in sorted(glob.glob(str(ROOT / f'results/package_eval/{s}/results*.json'))):
            for ver, v in json.loads(open(f, encoding='utf-8').read()).items():
                if isinstance(v, dict) and 'answers' in v and re.fullmatch(r'v1\d\d', ver):
                    for q, a in v['answers'].items():
                        data.setdefault(q, {})[ver] = a
    ai = {it['id'] for s in ('samples25', 'scidqa60', 'spiqaB60') for it in json.loads(
        (ROOT / f'results/evaluator_v2_20261014/ctx_v145/contexts_{s}.json').read_text(encoding='utf-8'))
        if it.get('domain', 'AI') == 'AI'}  # the package steers AI-paper questions only
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for q, by in sorted(data.items()):
            if q not in rows or q not in ai:
                continue
            newest = sorted(by, key=lambda v: -int(v[1:]))
            good, bad = [], []
            for v in newest:
                side = good if by[v]['ok'] else bad
                if by[v]['answer'].strip() and by[v]['answer'] not in [a for _, a in side]:
                    side.append((v, by[v]['answer']))
            for (vg, g), (vb, b) in list(zip(good, bad))[:per_question]:
                r = rows[q]
                f.write(json.dumps(dict(id=q, set=r['set'], messages=r['messages'], good=g, bad=b,
                                        good_version=vg, bad_version=vb), ensure_ascii=False) + '\n')
                n += 1
    print(f'{n} pairs -> {out}')


if __name__ == '__main__':
    main(*sys.argv[1:3])
