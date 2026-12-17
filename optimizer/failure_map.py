"""Failure map of graded answers: why each wrong answer is wrong.

For every question, the reference's required facts (numbers and rarity-weighted key terms, hh_policy.targets) are
looked up in the context and in the answer. A wrong answer is then classed as
  retrieval  - the context holds under half of the required facts, so the answer could not have been right;
  usage      - the context holds the facts but the answer carries much fewer of them than the context;
  judgement  - the answer carries most of what the context holds and is still judged wrong (reasoning, framing,
               a fact the term check cannot see, or judge strictness).
The judge's own reasoning is attached so each class can be read, and the shares drive which techniques to try.

    python optimizer/failure_map.py --contexts results/evaluator_v2_20261014/v71/contexts_all110.json \
        --answers results/evaluator_v2_20261014/v71/candidate.json --out results/atlas_kb/failure_map.json
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy

_WORD = re.compile(r'[a-z][a-z\-]{3,}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contexts', type=Path, required=True)
    ap.add_argument('--answers', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    items = json.loads(args.contexts.read_text(encoding='utf-8'))
    answers = json.loads(args.answers.read_text(encoding='utf-8'))
    # document frequency over all contexts, for rarity weights
    df = Counter()
    for it in items:
        df.update(set(_WORD.findall(it['contexts']['candidate'].lower())))
    rows = []
    for it in items:
        a = answers.get(it['id'])
        if a is None:
            continue
        numbers, terms = hh_policy.targets(it, df, len(items))
        ctx = hh_policy.coverage([it['contexts']['candidate']], numbers, terms)
        ans = hh_policy.coverage([a['answer']], numbers, terms)
        if a['binary'] >= 1:
            cls = 'correct'
        elif ctx < 0.5:
            cls = 'retrieval'
        elif ans < 0.6 * ctx:
            cls = 'usage'
        else:
            cls = 'judgement'
        rows.append(dict(id=it['id'], domain='DONES' if it.get('domain') == 'DONES' else 'AI', cls=cls,
                         context_coverage=round(ctx, 3), answer_coverage=round(ans, 3), tokens=a.get('tokens'),
                         question=it['question'], reference=it['reference'][:500], answer=a['answer'][:700]))
    wrong = [r for r in rows if r['cls'] != 'correct']
    summary = dict(n=len(rows), wrong=len(wrong), classes=Counter(r['cls'] for r in wrong),
                   by_domain={d: Counter(r['cls'] for r in wrong if r['domain'] == d) for d in ('AI', 'DONES')},
                   mean_context_coverage={c: round(sum(r['context_coverage'] for r in rows if r['cls'] == c) /
                                                   max(1, sum(r['cls'] == c for r in rows)), 3)
                                          for c in ('correct', 'retrieval', 'usage', 'judgement')})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(summary=summary, rows=rows), indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
