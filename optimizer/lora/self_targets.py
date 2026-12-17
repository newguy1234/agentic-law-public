"""Second adapter attempt: train on the model's own judged-correct answers, not the dataset references.

The first adapter (references as targets) learned the references' short style: 22-word answers, 109 -> 50 of 145 on
AI dev questions. Here the target of each training question is the base model's own answer to the package request,
kept only when the routed judge marks it correct against the reference. Training then only moves where the model
looks (evidence shuffled to any position, train_lora.shrink), not how it writes.

    python self_targets.py prompts  results/lora/train_raw.jsonl results/lora/train_prompts.jsonl
    python gen_dev.py --prompts results/lora/train_prompts.jsonl --four-bit --out-dir results/lora/self
    python self_targets.py select   results/lora/train_raw.jsonl results/lora/self/dev_answers_base.jsonl results/lora/train_self.jsonl
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))


def rows(path, min_support=0.6):
    for line in open(path, encoding='utf-8'):
        r = json.loads(line)
        if float(r['support']) >= min_support and 8 <= len(r['answer'].split()) <= 200:
            yield r


def prompts(raw, out):
    n = 0
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows(raw):
            f.write(json.dumps(dict(id=r['id'], set='train', messages=r['messages'], max_new_tokens=800), ensure_ascii=False) + '\n')
            n += 1
    print(f'{n} training prompts -> {out}')


def select(raw, answers, out):
    import binary_judge as bj
    bj.VERDICTS = bj.ev.Store(ROOT / 'results/lora/self/verdicts.jsonl')
    ans = {json.loads(l)['id']: json.loads(l) for l in open(answers, encoding='utf-8')}
    kept = total = 0
    with open(out, 'w', encoding='utf-8') as f:
        for r in rows(raw):
            a = ans.get(r['id'])
            if not a:
                continue
            total += 1
            v = bj.grade_routed(r['question'], r['answer'], a['answer'], 'AI')
            if v.get('correct') and a['new_tokens'] < 800:  # judged correct and not cut off
                f.write(json.dumps(dict(r, answer=a['answer'], reference=r['answer'], support=1.0), ensure_ascii=False) + '\n')
                kept += 1
            if total % 100 == 0:
                print(f'  judged {total}, kept {kept}', flush=True)
    print(f'kept {kept} of {total} self answers -> {out}')


if __name__ == '__main__':
    {'prompts': prompts, 'select': select}[sys.argv[1]](*sys.argv[2:])
