"""Paired answer-level comparison of two context sets (and optionally two prompts) on the dev questions.

Each side is a contexts.json from dev_contexts.py. Answers and verdicts are cached by content in the
evaluator directory, so a baseline is generated once and reused by every later comparison. Both graders
run on every answer: the holistic 0/0.5/1 judge and the reference-point judge (grade and coverage).

    python optimizer/dev_eval.py --baseline <dir>/v57/contexts.json --candidate <dir>/v66/contexts.json --out <dir>/v66
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import comb
from pathlib import Path
import random
import time

import binary_judge as bj
import evolve_v60 as ev
import point_judge as pj


def sign_test(wins, losses):
    """Two-sided exact sign test on untied pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, k) for k in range(0, min(wins, losses) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap(diffs, rounds=4000, seed=20261014):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(rng.choice(diffs) for _ in range(n)) / n for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds)]


BINARY_ONLY = False


def run(items, system):
    items = list(items)
    with ThreadPoolExecutor(ev.PARALLEL) as pool:
        answers = dict(pool.map(lambda i: (i['id'], ev.answer(i, system, 'candidate')), items))

    def grade(item):
        a = answers[item['id']]
        if BINARY_ONLY:  # the competition's verdict form; skips the two slower diagnostic graders
            h, p = dict(score=0.0), dict(score=0.0, coverage=0.0, invalid=False)
        else:
            h = ev.judge(item['question'], item['reference'], a['answer'])
            p = pj.grade(item['question'], item['reference'], a['answer'])
        b = bj.grade(item['question'], item['reference'], a['answer'])
        return item['id'], dict(binary=float(b['correct']), binary_invalid=b['invalid'], holistic=h['score'], holistic_invalid=h.get('errors') == 'judge output invalid',
                                point=p['score'], coverage=p['coverage'], point_invalid=p['invalid'],
                                tokens=a['tokens'], truncated=a['truncated'], answer=a['answer'])
    with ThreadPoolExecutor(ev.PARALLEL) as pool:
        return dict(pool.map(grade, items))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--baseline', type=Path, required=True)
    ap.add_argument('--candidate', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--baseline-prompt', type=Path)
    ap.add_argument('--candidate-prompt', type=Path)
    ap.add_argument('--binary-only', action='store_true')
    ap.add_argument('--num-ctx', type=int, default=0, help='answer context window for the candidate side only (larger evidence budgets)')
    ap.add_argument('--store', type=Path, default=ev.ROOT / 'results/evaluator_v2_20261014/store')
    args = ap.parse_args()
    global BINARY_ONLY
    BINARY_ONLY = args.binary_only
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    args.store.mkdir(parents=True, exist_ok=True)
    ev.ANSWER_OPTIONS['num_predict'] = 2048
    ev.JUDGE_OPTIONS['num_predict'] = 512
    ev.ANSWERS = ev.Store(args.store / 'answers.jsonl')
    ev.VERDICTS = ev.Store(args.store / 'verdicts.jsonl')
    pj.POINTS = ev.Store(args.store / 'points.jsonl')
    pj.GRADES = ev.Store(args.store / 'grades.jsonl')
    bj.VERDICTS = ev.Store(args.store / 'binary.jsonl')
    prompt = lambda path: path.read_text(encoding='utf-8-sig').strip() if path else ev.V57_PROMPT
    base_items = json.loads(args.baseline.read_text(encoding='utf-8'))
    cand_items = {i['id']: i for i in json.loads(args.candidate.read_text(encoding='utf-8'))}
    started = time.monotonic()
    baseline = run(base_items, prompt(args.baseline_prompt))
    ev.save(out / 'baseline.json', baseline)
    if args.num_ctx:   # only the candidate needs the larger window; the baseline keeps its cached answers
        ev.ANSWER_OPTIONS['num_ctx'] = args.num_ctx
    candidate = run([cand_items[i['id']] for i in base_items], prompt(args.candidate_prompt))
    ev.save(out / 'candidate.json', candidate)
    report = dict(baseline=str(args.baseline), candidate=str(args.candidate), families={})
    for family in sorted({i['family'] for i in base_items}) + ['all']:
        ids = [i['id'] for i in base_items if family in (i['family'], 'all')]
        row = dict(n=len(ids), identical_answers=sum(baseline[q]['answer'] == candidate[q]['answer'] for q in ids))
        for metric in ('binary', 'holistic', 'point', 'coverage'):
            diffs = [candidate[q][metric] - baseline[q][metric] for q in ids]
            wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
            low, high = bootstrap(diffs)
            row[metric] = dict(baseline=sum(baseline[q][metric] for q in ids) / len(ids),
                               candidate=sum(candidate[q][metric] for q in ids) / len(ids),
                               wins=wins, losses=losses, sign_p=sign_test(wins, losses), diff_ci95=[low, high])
        row['tokens'] = dict(baseline=sum(baseline[q]['tokens'] for q in ids) / len(ids),
                             candidate=sum(candidate[q]['tokens'] for q in ids) / len(ids))
        row['invalid'] = dict(holistic=sum(r[q]['holistic_invalid'] for r in (baseline, candidate) for q in ids),
                              point=sum(r[q]['point_invalid'] for r in (baseline, candidate) for q in ids))
        report['families'][family] = row
    # The competition metric: binary verdicts, averaged within DONES and within AI, then across the two.
    domain = {i['id']: 'DONES' if i.get('domain') == 'DONES' else 'AI' for i in base_items}
    report['domain_balanced_binary'] = {}
    for name, side in (('baseline', baseline), ('candidate', candidate)):
        score, per_domain = bj.balanced({q: side[q]['binary'] for q in domain}, domain)
        report['domain_balanced_binary'][name] = dict(balanced=score, per_domain=per_domain)
    report['seconds'] = time.monotonic() - started
    report['limitation'] = 'Same-model local grading on development questions; not a competition score.'
    ev.save(out / 'report.json', report)
    for family, row in report['families'].items():
        print(family, row['n'], *(f"{m} {row[m]['baseline']:.3f}->{row[m]['candidate']:.3f} "
                                  f"({row[m]['wins']}/{row[m]['losses']}, p={row[m]['sign_p']:.2f})"
                                  for m in ('binary', 'holistic', 'point', 'coverage')), flush=True)
    print(json.dumps(report['domain_balanced_binary']), flush=True)


if __name__ == '__main__':
    main()
