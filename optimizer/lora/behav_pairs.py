"""Contrast pairs for "away from failure behaviour" steering: refusing ("the paper does not state ...") and very short
answers, the two behaviours that go with wrong verdicts in 2,175 judged AI dev answers (refusal phrase: 0.60 correct vs
0.72 without; under 60 words: 0.58 vs 0.70 overall). Each pair is the same request followed by a judged-wrong answer
showing the behaviour (bad) and a judged-correct answer without it (good), so good - bad points away from the behaviour.

  training questions  wrong base answer that refuses vs its judged-correct STaR rewrite        (set 'star_behav')
  dev questions       across all non-adapter judged runs: wrong refusing / short answer vs a
                      correct full answer to the same question                                     (set = dev set)
Dev pairs carry their set so steer_vector.py --fold can build directions that leave a set out (cross-fitting).

    python behav_pairs.py results/lora/behav/pairs.jsonl
"""
import glob
import json
import re
import sys
from pathlib import Path

L = Path(__file__).resolve().parents[2] / 'results/lora'
REF = re.compile(r"(does not (explicitly )?(state|mention|provide|specify|discuss|report|describe|say)|not (explicitly )?"
                 r"(stated|mentioned|specified|provided|reported|discussed)|no information|is unclear|cannot be determined)", re.I)


def bad_kind(t):
    return 'refusal' if REF.search(t) else 'short' if len(t.split()) < 70 else None


def main(out):
    pairs = []
    base = {json.loads(l)['id']: json.loads(l)['answer'] for l in open(L / 'self/dev_answers_base.jsonl', encoding='utf-8')}
    for r in map(json.loads, open(L / 'train_star.jsonl', encoding='utf-8')):
        b = base.get(r['id'])
        if r.get('star') and b and bad_kind(b) and not REF.search(r['answer']):
            pairs.append(dict(id=r['id'], messages=r['messages'], good=r['answer'], bad=b, set='star_behav', kind=bad_kind(b)))
    rows = {json.loads(l)['id']: json.loads(l) for l in open(L / 'dev_prompts.jsonl', encoding='utf-8')}
    by = {}
    files = sorted(f for f in glob.glob(str(L / '**/*.routed.judged.json'), recursive=True) if 'adapter' not in f)
    files.sort(key=lambda f: 'dev_answers_base' not in f)  # base answers first, so they are preferred on either side
    for f in files:
        for k, v in json.load(open(f, encoding='utf-8')).items():
            if v['set'] != 'dones':
                by.setdefault(k, []).append((v['ok'], v['answer'], v['set']))
    for k, a in by.items():
        bad = next(((t, s) for ok, t, s in a if not ok and bad_kind(t)), None)
        good = next((t for ok, t, s in a if ok and not REF.search(t) and len(t.split()) >= 90), None)
        if bad and good and k in rows:
            pairs.append(dict(id=k, messages=rows[k]['messages'], good=good, bad=bad[0], set=bad[1], kind=bad_kind(bad[0])))
    with open(out, 'w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    from collections import Counter
    print(len(pairs), 'pairs', Counter((p['set'], p['kind']) for p in pairs))


if __name__ == '__main__':
    main(sys.argv[1])
