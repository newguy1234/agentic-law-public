"""Second-pass verification of drafted answers (a cheap Chain-of-Verification variant).

The model sees the question, the same retrieved context and its own draft, and checks the draft's central claim and
the question's premise against the context. It replies KEEP when the draft is supported (a few tokens, so the cost
on the server is one extra prefill), otherwise it writes the corrected answer.

    python optimizer/verify_pass.py --contexts <contexts.json> --drafts <candidate.json> --out <dir>
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import binary_judge as bj
import evolve_v60 as ev

VERIFY_PROMPT = (
    'You check a drafted answer against the retrieved context before it is sent. Decide whether the draft\'s central '
    'claim is the one the context supports, from the document the question names when it names one; whether every '
    'specific value, name and reason in it appears in the context; and whether the question rests on a premise that the '
    'context contradicts. If the draft passes all three checks, reply with the single word KEEP. Otherwise reply with '
    'the corrected answer only: answer the exact question directly, state plainly when the context contradicts the '
    'question\'s premise, give the authors\' stated reasons, values and units, and do not add claims the context does '
    'not support.')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contexts', type=Path, required=True)
    ap.add_argument('--drafts', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    items = json.loads(args.contexts.read_text(encoding='utf-8'))
    drafts = json.loads(args.drafts.read_text(encoding='utf-8'))
    items = [i for i in items if i['id'] in drafts]
    store = ev.Store(ev.ROOT / 'results/evaluator_v2_20261014/store/answers_verify.jsonl')
    bj.VERDICTS = ev.Store(ev.ROOT / 'results/evaluator_v2_20261014/store/binary.jsonl')
    options = dict(ev.ANSWER_OPTIONS, num_predict=2048)

    def run(item):
        draft = drafts[item['id']]['answer']
        user = (ev.user_message(item['question'], item['contexts']['candidate'])
                + f'\n\nDrafted answer:\n{draft}\n\nReply KEEP or the corrected answer.')
        key = ev.digest('verify', VERIFY_PROMPT, user, json.dumps(options, sort_keys=True))
        row = store.get(key)
        if row is None:
            result = ev.generate(ev.chatml(VERIFY_PROMPT, user), options)
            row = dict(key=key, id=item['id'], answer=result.get('response', '').strip(), tokens=result.get('eval_count', 0))
            store.put(row)
        kept = row['answer'].strip().strip('.').upper().startswith('KEEP') and len(row['answer']) < 40
        final = draft if kept else row['answer']
        verdict = bj.grade(item['question'], item['reference'], final)
        return item['id'], dict(binary=float(verdict['correct']), kept=kept, verify_tokens=row['tokens'], answer=final,
                                draft_binary=drafts[item['id']]['binary'], domain='DONES' if item.get('domain') == 'DONES' else 'AI')
    started = time.monotonic()
    with ThreadPoolExecutor(ev.PARALLEL) as pool:
        results = dict(pool.map(run, items))
    score, per_domain = bj.balanced({q: r['binary'] for q, r in results.items()}, {q: r['domain'] for q, r in results.items()})
    report = dict(n=len(results), balanced=score, per_domain=per_domain, kept=sum(r['kept'] for r in results.values()),
                  mean_verify_tokens=sum(r['verify_tokens'] for r in results.values()) / len(results),
                  rewritten=[q for q, r in results.items() if not r['kept']], seconds=time.monotonic() - started)
    ev.save(args.out / 'results.json', results)
    ev.save(args.out / 'report.json', report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
