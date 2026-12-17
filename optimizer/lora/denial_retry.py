"""Gated retry for answers that deny the paper covers the question ("The paper does not state ...").

On dev, v156's denial-style AI answers are wrong 7 of 12 times (all answers: about 1 in 5), and the failure map shows
the evidence was in the context for most of them. Only those answers are regenerated, with one extra system
instruction; every other answer is untouched.

    python optimizer/lora/denial_retry.py prompts   # writes results/lora/denial/prompts.jsonl + ids.json
    (then gen_dev.py --prompts results/lora/denial/prompts.jsonl --four-bit --out-dir results/lora/denial)
    python optimizer/lora/denial_retry.py judge     # needs the experiment server; base vs retry, 3-seed vote
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / 'results/lora'
OUT = L / 'denial'
DENIAL = re.compile(r"\b(does not (explicitly )?(state|describe|mention|discuss|provide|specify|quote|include|say)|"
                    r"is not (directly |explicitly )?(quoted|described|stated|mentioned|provided)|context does not|"
                    r"not explicitly)", re.I)
RETRY = (" Your first draft said the paper or the context does not address this question. Look again: the context comes "
         "from the named paper. Answer with what the authors do, state or argue that bears on the question (their design "
         "choice, result or reasoning), in their own terms. Say the paper does not cover it only if no passage relates to "
         "the question at all.")


def prompts():
    OUT.mkdir(exist_ok=True)
    rows = json.loads((L / 'failmap/failmap.json').read_text(encoding='utf-8'))
    ids = [r['id'] for r in rows if r['domain'] == 'AI' and DENIAL.search(r['answer'][:250])]
    P = {r['id']: r for r in map(json.loads, open(L / 'dev_prompts.jsonl', encoding='utf-8'))}
    with open(OUT / 'prompts.jsonl', 'w', encoding='utf-8') as f:
        for k in ids:
            p = dict(P[k])
            m = [dict(x) for x in p['messages']]
            m[0]['content'] += RETRY
            p['messages'] = m
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    (OUT / 'ids.json').write_text(json.dumps(ids))
    print(len(ids), 'denial answers:', ids)


def judge():
    sys.path.insert(0, str(ROOT / 'optimizer'))
    import binary_judge as bj
    bj.VERDICTS = bj.ev.Store(L / 'verdicts.jsonl')
    rows = {r['id']: r for r in json.loads((L / 'failmap/failmap.json').read_text(encoding='utf-8'))}
    new = {r['id']: r['answer'] for r in map(json.loads, open(OUT / 'dev_answers_base.jsonl', encoding='utf-8'))}
    res = []
    for k, a in new.items():
        r = rows[k]
        b = bj.grade_v2_vote(r['question'], r['reference'], r['answer'], 'AI')['correct']
        x = bj.grade_v2_vote(r['question'], r['reference'], a, 'AI')['correct']
        res.append(dict(id=k, base=bool(b), retry=bool(x), still_denies=bool(DENIAL.search(a[:250])), answer=a))
        print(f'{k:28} base {b!s:5} retry {x!s:5} still denies {res[-1]["still_denies"]}', flush=True)
    (OUT / 'judged.json').write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding='utf-8')
    print(f'base {sum(r["base"] for r in res)}  retry {sum(r["retry"] for r in res)}  of {len(res)}  '
          f'gains {[r["id"] for r in res if r["retry"] and not r["base"]]}  losses {[r["id"] for r in res if r["base"] and not r["retry"]]}')


if __name__ == '__main__':
    {'prompts': prompts, 'judge': judge}[sys.argv[1]]()
