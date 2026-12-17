"""Two literature-backed answer-side experiments on v135's own prompts and contexts.

retry: answers that abstain get a second call (R1 instructed, Zhou et al. 2023; R2 quote then answer, Yu et al. 2024 /
       Sun et al. 2023 with the quotes last, Liu et al. 2024). Every other answer stays byte-identical.
select: the model picks among three saved answers (USC, Chen et al. 2023); no context (U0) or with context (U1).

    python optimizer/exp_abstain_select.py --set scidqa60
Writes results/package_eval/<set>/exp_abstain_select.json.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj
from package_eval import load_package, E, ROOT

PACKAGE = 'dist/submission_v135_v134_routedstop_candidate'
BASE = {'dones': 'ctx_v114', 'samples25': 'ctx_v114', 'scidqa60': 'sweep_S0', 'spiqaB60': 'sweep_S0'}
ABSTAIN = re.compile(
    r"\b(?:does|do|did) not (?:explicitly |directly |specifically )?"
    r"(?:state|mention|report|provide|identify|address|describe|discuss|specify|give|define|explain|reference)"
    r"|\b(?:doesn't|don't) (?:state|mention|report|provide|specify)"
    r"|\bnot explicitly\b|\bno explicit\b"
    r"|\bnot (?:stated|mentioned|specified|provided|given|discussed|described|reported)\b"
    r"|\bno (?:definition|information|mention)\b|\bcannot be determined\b", re.I)
R1_SENTENCE = ('Earlier reading of this context wrongly concluded that it is silent on the question. Read the passages '
               'again and answer with what they do say, in the authors\' terms. ')
QUOTE_SYSTEM = ('Copy, word for word, the two to four sentences of the context that bear most directly on the question. '
                'Output only those sentences, one per line. If some are only loosely related, copy them anyway.')
USC_TAIL = ('Evaluate these responses and select the most consistent one, the response whose claims the others agree '
            'with most. Reply with the words "Best: Response" and its number, and nothing else.')
USC_CTX_TAIL = ('Select the response best supported by the context above, the one whose specific claims the passages '
                'state. Reply with the words "Best: Response" and its number, and nothing else.')


def call(system, user, cap=800):
    opts = dict(temperature=0, seed=83, num_ctx=12288, num_batch=1024, num_predict=int(cap))
    key = ev.digest('pkg', system, user, str(cap))
    row = ev.ANSWERS.get(key)
    if row is None:
        r = ev.generate(ev.chatml(system, user), opts)
        row = dict(key=key, answer=r.get('response', '').strip(), tokens=r.get('eval_count', 0))
        ev.ANSWERS.put(row)
    return row['answer']


def pick(system, user, n):
    m = re.search(r'Response\s*(\d)', call(system, user, 12))
    i = int(m.group(1)) - 1 if m else -1
    return i if 0 <= i < n else None


def order(qid, n):
    """Fixed per-question rotation so that the selector cannot learn a position."""
    s = int(hashlib.md5(qid.encode()).hexdigest(), 16) % n
    return [(i + s) % n for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    ap.add_argument('--only', choices=['retry', 'select'])
    args = ap.parse_args()
    out = ROOT / 'results/package_eval' / args.set
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    bj.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    m = load_package('v135', PACKAGE)
    items = json.loads((E / BASE[args.set] / f'contexts_{args.set}.json').read_text(encoding='utf-8'))
    saved = json.loads((out / 'results_v135_v135r.json').read_text(encoding='utf-8'))
    A, B = saved['v135']['answers'], saved['v135r']['answers']
    old = out / ('results_v114_v135.json' if (out / 'results_v114_v135.json').exists() else 'results_v114_v133_v135.json')
    C = json.loads(old.read_text(encoding='utf-8'))['v114']['answers']
    captured = {}

    def fake(tokenizer, model, messages, cap):
        captured.update(system=messages[0]['content'], user=messages[1]['content'], cap=cap)
        return call(messages[0]['content'], messages[1]['content'], cap)
    m._generate_plain = fake
    rows = {}
    for it in items:
        q, qid, dom = it['question'], it['id'], it.get('domain', 'AI')
        ctx = it['contexts']['candidate']
        text = m._lean_answer(q, ctx, None, None)
        row = rows[qid] = dict(domain=dom, a_ok=A[qid]['ok'], b_ok=B[qid]['ok'], c_ok=C[qid]['ok'], same=text == A[qid]['answer'])
        if args.only != 'select':
            row['abstain'] = bool(ABSTAIN.search(text[:200]))
            if row['abstain']:
                sysp, user = captured['system'], captured['user']
                r1 = call(R1_SENTENCE + sysp, user, captured['cap'])
                quotes = call(QUOTE_SYSTEM, f"Context:\n{ctx}\n\nQuestion: {q}", 300)
                r2 = call(sysp, f"{user}\n\nPassages that bear most directly on it:\n{quotes}\n\nQuestion (answer this): {q}", captured['cap'])
                for tag, t in (('r1', r1), ('r2', r2)):
                    row[tag] = t
                    row[tag + '_ok'] = bool(bj.grade_routed(q, it['reference'], t, dom)['correct'])
                    row[tag + '_abstain'] = bool(ABSTAIN.search(t[:200]))
                row['a_answer'] = text
        if args.only != 'retry':
            cands = [A[qid]['answer'], B[qid]['answer'], C[qid]['answer']]
            oks = [A[qid]['ok'], B[qid]['ok'], C[qid]['ok']]
            rot = order(qid, 3)
            listing = '\n\n'.join(f'Response {k + 1}: {cands[j]}' for k, j in enumerate(rot))
            u0 = pick('You compare candidate answers.', f'Question: {q}\n\n{listing}\n\n{USC_TAIL}', 3)
            u1 = pick('You compare candidate answers.', f'Context:\n{ctx}\n\nQuestion: {q}\n\n{listing}\n\n{USC_CTX_TAIL}', 3)
            for tag, k in (('u0', u0), ('u1', u1)):
                j = 0 if k is None else rot[k]
                row[tag] = 'abc'[j]
                row[tag + '_ok'] = oks[j]
        print(qid, {k: v for k, v in row.items() if k.endswith('_ok') or k == 'abstain'}, flush=True)
    (out / 'exp_abstain_select.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    n = len(rows)
    print('SUMMARY', args.set, 'n', n, 'a', sum(r['a_ok'] for r in rows.values()))
    for tag in ('u0', 'u1'):
        if any(tag + '_ok' in r for r in rows.values()):
            print(' ', tag, sum(r[tag + '_ok'] for r in rows.values()),
                  'picks', {x: sum(r[tag] == x for r in rows.values()) for x in 'abc'})
    ab = [r for r in rows.values() if r.get('abstain')]
    for tag in ('r1', 'r2'):
        if ab:
            print(' ', tag, 'abstained', len(ab), 'a right', sum(r['a_ok'] for r in ab), f'{tag} right', sum(r[tag + '_ok'] for r in ab),
                  'still abstain', sum(r[tag + '_abstain'] for r in ab))


if __name__ == '__main__':
    main()
