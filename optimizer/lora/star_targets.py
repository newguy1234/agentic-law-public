"""STaR rationalization targets (Zelikman et al. 2022) for the questions the base model answers wrongly.

self_targets.py keeps the model's own judged-correct answers; those only teach what the model already does. Here, for
each training question it got wrong, the model answers the same package request again with the reference answer
given as a hint, in its usual style and length, and the rewrite is kept only when the judge marks it correct and it
does not mention the hint. Training then sees these questions with a correct answer in the package's own style
(not the short dataset reference, which ruined the first adapter).

Only questions whose reference is well supported by the training context are used (support >= 0.75), so the
adapter is not taught to state facts that are not in its context (most SciDQA rebuttal-only references).
Needs the Ollama experiment server (start_olmo32b_fast.ps1).

    python star_targets.py results/lora/train_raw.jsonl results/lora/self/dev_answers_base.jsonl \
        results/lora/train_self.jsonl results/lora/train_star.jsonl
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'optimizer'))
import binary_judge as bj  # noqa: E402

ev = bj.ev
HINT = ('\n\nFor checking only, a reviewer\'s reference answer to this question:\n{ref}\n\n'
        'Answer the question again in your usual format and length, from the context. Your answer must state the '
        'key point of the reference answer, which the context supports. Do not mention the reference or a reviewer.')
OPTIONS = dict(temperature=0, seed=7, num_ctx=12288, num_batch=1024, num_predict=800)
LEAK = re.compile(r'\b(reference answer|reviewer|the reference)\b', re.I)


def main(raw, base_answers, self_targets, out, min_support=0.75):
    bj.VERDICTS = ev.Store(ROOT / 'results/lora/self/verdicts.jsonl')
    store = ev.Store(ROOT / 'results/lora/self/star_rewrites.jsonl')
    kept_ids = {json.loads(l)['id'] for l in open(self_targets, encoding='utf-8')}
    base = {json.loads(l)['id']: json.loads(l) for l in open(base_answers, encoding='utf-8')}
    todo = []
    for line in open(raw, encoding='utf-8'):
        r = json.loads(line)
        if r['id'] in base and r['id'] not in kept_ids and float(r['support']) >= min_support \
                and 8 <= len(r['answer'].split()) <= 200 and len(r['messages'][1]['content']) <= 40000:  # fits num_ctx with the hint
            todo.append(r)
    print(f'{len(todo)} wrong answers with well-supported references', flush=True)
    rows, n = [], 0
    for r in todo:
        system, user = r['messages'][0]['content'], r['messages'][1]['content']
        key = ev.digest('star', system, user, r['answer'])
        row = store.get(key)
        if row is None:
            text = ev.generate(ev.chatml(system, user + HINT.format(ref=r['answer'][:3000])), OPTIONS).get('response', '').strip()
            row = dict(key=key, id=r['id'], text=text)
            store.put(row)
        n += 1
        text = row['text']
        if text and not LEAK.search(text):
            v = bj.grade_routed(r['question'], r['answer'], text, 'AI')
            if v.get('correct'):
                rows.append(dict(r, answer=text, reference=r['answer'], support=1.0, star=True))
        if n % 25 == 0:
            print(f'  rewritten {n}/{len(todo)}, kept {len(rows)}', flush=True)
    with open(out, 'w', encoding='utf-8') as f:
        for line in open(self_targets, encoding='utf-8'):
            f.write(line if line.endswith('\n') else line + '\n')
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(f'STAR_DONE kept {len(rows)} of {len(todo)} rewrites; {len(kept_ids) + len(rows)} training targets -> {out}', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:5])
