"""Second generation for facility questions only (_LIBRARY_DOMAIN); AI questions stay byte-identical, and about 30 extra
generations fit the runtime budget.

Q: quote then answer (Sun et al. 2023; Yu et al. 2024), the quotes placed last in the prompt (Liu et al. 2024).
V: draft, then check its specifics against the context and rewrite (Dhuliawala et al. 2023; He et al. 2024).

    python optimizer/exp_dones_twopass.py --set dones
Writes results/package_eval/<set>/exp_dones_twopass.json.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj
from package_eval import load_package, E, ROOT
from exp_abstain_select import call, PACKAGE, BASE, QUOTE_SYSTEM

VERIFY_SENTENCE = ('A draft answer follows the question. Check each name, value, unit and mechanism in the draft against '
                   'the context, keep what the context supports, and correct or remove what it contradicts. Output only '
                   'the final answer. ')
# W: V with the terse ending replaced; V had cut syn2-dones-117919 to "90.0 wt%"
VERIFY_SENTENCE2 = ('A draft answer follows the question. Check each name, value, unit and mechanism in the draft against '
                    'the context, keep what the context supports, and correct or remove what it contradicts. Then write '
                    'the full answer again in complete sentences, with its values, units and the reason it gives; '
                    'output only that answer. ')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--set', required=True)
    args = ap.parse_args()
    out = ROOT / 'results/package_eval' / args.set
    ev.ANSWERS = ev.Store(out / 'answers.jsonl')
    bj.VERDICTS = ev.Store(out / 'verdicts.jsonl')
    m = load_package('v135', PACKAGE)
    items = json.loads((E / BASE[args.set] / f'contexts_{args.set}.json').read_text(encoding='utf-8'))
    A = json.loads((out / 'results_v135_v135r.json').read_text(encoding='utf-8'))['v135']['answers']
    captured = {}

    def fake(tokenizer, model, messages, cap):
        captured.update(system=messages[0]['content'], user=messages[1]['content'], cap=cap)
        return call(messages[0]['content'], messages[1]['content'], cap)
    m._generate_plain = fake
    rows = {}
    for it in items:
        q, qid, dom = it['question'], it['id'], it.get('domain', 'AI')
        if not m._LIBRARY_DOMAIN.search(q):
            continue
        ctx = it['contexts']['candidate']
        text = m._lean_answer(q, ctx, None, None)
        sysp, user, cap = captured['system'], captured['user'], captured['cap']
        quotes = call(QUOTE_SYSTEM, f"Context:\n{ctx}\n\nQuestion: {q}", 300)
        answer_q = call(sysp, f"{user}\n\nPassages that bear most directly on it:\n{quotes}\n\nQuestion (answer this): {q}", cap)
        answer_v = call(VERIFY_SENTENCE + sysp, f"{user}\n\nDraft answer: {text}\n\nFinal answer to: {q}", cap)
        answer_w = call(VERIFY_SENTENCE2 + sysp, f"{user}\n\nDraft answer: {text}\n\nFinal answer to: {q}", cap)
        row = rows[qid] = dict(domain=dom, a_ok=A[qid]['ok'], same=text == A[qid]['answer'], a=text, quotes=quotes,
                               q=answer_q, v=answer_v, w=answer_w)
        for tag, t in (('q', answer_q), ('v', answer_v), ('w', answer_w)):
            row[tag + '_ok'] = bool(bj.grade_routed(q, it['reference'], t, dom)['correct'])
        print(qid, {k: v for k, v in row.items() if k.endswith('_ok')}, flush=True)
    (out / 'exp_dones_twopass.json').write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding='utf-8')
    print('SUMMARY', args.set, 'n', len(rows), *(f"{t} {sum(r[t + '_ok'] for r in rows.values())}" for t in 'aqvw'))


if __name__ == '__main__':
    main()
