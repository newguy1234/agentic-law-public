"""Answer-level test of requirement guidance: a per-question checklist (from the guided requirement extractor) and a
premise note (premise.py on the retrieved context) appended to the answer request, compared with the same system
prompt and context without them. Binary judge, domain-balanced, with generated tokens as the time proxy.

    python optimizer/answer_variants.py --contexts <contexts.json> --system <prompt.txt> --out <dir> [--no-checklist] [--no-premise]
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
import premise

LINES = {
    # 'Begin with yes or no' was dropped: forcing an early verdict cost 19 verdicts against 2 in the concise-answer test.
    'needs_yes_no': 'Say whether the source supports the claim in the question, and why.',
    'needs_value': 'State the specific value{unit}.',
    'needs_calculation': 'Show the one-line calculation with its inputs.',
    'needs_explanation': 'Give the cause or mechanism the source states.',
    'needs_comparison': 'Address each item being compared.',
    'needs_definition': 'Give the definition the source uses.',
    'needs_procedure': 'Give the steps or method in order.',
    'needs_named_item': 'Name the specific method, component or item.',
}


def checklist(req):
    if not req:
        return ''
    unit = f" with its unit ({req['unit']})" if req.get('needs_unit') and req.get('unit') else (' with its unit' if req.get('needs_unit') else '')
    lines = [LINES[k].format(unit=unit) for k in LINES if req.get(k)]
    return ('Requirements for this answer:\n' + '\n'.join(f'- {x}' for x in lines)) if lines else ''


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--contexts', type=Path, required=True)
    ap.add_argument('--system', type=Path)
    ap.add_argument('--requirements', type=Path, default=Path('results/requirements_llm_v3/feature_questions.json'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--no-checklist', action='store_true')
    ap.add_argument('--no-premise', action='store_true')
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    system = args.system.read_text(encoding='utf-8-sig').strip() if args.system else ev.V57_PROMPT
    reqs = {r['id']: r.get('llm') or {} for r in json.loads(args.requirements.read_text(encoding='utf-8'))}
    items = json.loads(args.contexts.read_text(encoding='utf-8'))
    store = ev.Store(ev.ROOT / 'results/evaluator_v2_20261014/store/answers_variants.jsonl')
    bj.VERDICTS = ev.Store(ev.ROOT / 'results/evaluator_v2_20261014/store/binary.jsonl')
    options = dict(ev.ANSWER_OPTIONS, num_predict=2048)

    def run(item):
        context = item['contexts']['candidate']
        extra = []
        if not args.no_premise:
            note = premise.note(premise.conflicts(item['question'], [context]))
            if note:
                extra.append(note)
        if not args.no_checklist:
            c = checklist(reqs.get(item['id']))
            if c:
                extra.append(c)
        user = ev.user_message(item['question'], context) + ('\n\n' + '\n\n'.join(extra) if extra else '')
        key = ev.digest('variant', system, user, json.dumps(options, sort_keys=True))
        row = store.get(key)
        if row is None:
            result = ev.generate(ev.chatml(system, user), options)
            row = dict(key=key, id=item['id'], answer=result.get('response', '').strip(), tokens=result.get('eval_count', 0))
            store.put(row)
        verdict = bj.grade(item['question'], item['reference'], row['answer'])
        return item['id'], dict(binary=float(verdict['correct']), tokens=row['tokens'], answer=row['answer'], extra=extra,
                                domain='DONES' if item.get('domain') == 'DONES' else 'AI')
    started = time.monotonic()
    with ThreadPoolExecutor(ev.PARALLEL) as pool:
        results = dict(pool.map(run, items))
    score, per_domain = bj.balanced({q: r['binary'] for q, r in results.items()}, {q: r['domain'] for q, r in results.items()})
    report = dict(n=len(results), balanced=score, per_domain=per_domain, mean_tokens=sum(r['tokens'] for r in results.values()) / len(results),
                  with_premise_note=sum(any(e.startswith('Check the premise') for e in r['extra']) for r in results.values()),
                  with_checklist=sum(any(e.startswith('Requirements') for e in r['extra']) for r in results.values()),
                  seconds=time.monotonic() - started, system=str(args.system), checklist=not args.no_checklist, premise=not args.no_premise)
    ev.save(out / 'results.json', results)
    ev.save(out / 'report.json', report)
    print(json.dumps(report, indent=1), flush=True)


if __name__ == '__main__':
    main()
