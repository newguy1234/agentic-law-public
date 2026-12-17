"""Calibrate local judge rubrics against Claude's strict grades (results/atlas_kb/strict_grades_samples.json), which
track the hidden leaderboard. The current binary rubric agrees on DONES but passes every AI answer that gives a
plausible but different reason; rubric B asks for the reference's paper-specific key point first.

    python optimizer/judge_calibrate.py
"""
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evolve_v60 as ev
import binary_judge as bj

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
OUT = ROOT / 'results/judge_calibration'

KEYPOINT = """You are grading a question-answering benchmark whose reference answers were written by the paper authors.

Question:
{question}

Reference answer:
{gold}

Candidate answer:
{pred}

Work in steps, one line each:
KEY POINT: the specific fact, value, mechanism or reason in the reference that a correct answer must contain (the
paper-specific point, not general background that any answer would mention).
CANDIDATE HAS IT: quote the candidate's closest phrase to the key point, or write "absent".
DIFFERENT CLAIM: does the candidate put forward a different or contradicting central reason, value, definition or
conclusion instead of the key point? yes/no.
The candidate is CORRECT only if it states the key point (paraphrase and rounding are fine) and does not replace it
with a different central claim. A fluent, plausible or generic answer that lacks the reference's specific point is
INCORRECT even if it is partly true. Extra correct detail is fine. Ignore citation markers like [D12].
Then a final line: VERDICT: CORRECT or VERDICT: INCORRECT"""

RUBRICS = {'A_current': bj.RUBRIC, 'B_keypoint': KEYPOINT}
_V = re.compile(r'VERDICT:\s*(CORRECT|INCORRECT)', re.I)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    store = ev.Store(OUT / 'verdicts.jsonl')
    grades = json.loads((ROOT / 'results/atlas_kb/strict_grades_samples.json').read_text(encoding='utf-8'))
    items = {i['id']: i for i in json.loads((E / 'prompt_ga_contexts_d1_p30.json').read_text(encoding='utf-8'))}
    answers = {'v71_current': json.loads((E / 'v71/candidate.json').read_text(encoding='utf-8')),
               'ga_9c3c5b3804': json.loads((ROOT / 'results/prompt_ga/runs/9c3c5b3804/results.json').read_text(encoding='utf-8'))}
    rows = []
    for system, labels in (('v71_current', grades['v71_current']), ('ga_9c3c5b3804', grades['ga_9c3c5b3804'])):
        for qid, label in labels.items():
            a = answers[system].get(qid)
            if a and qid in items:
                rows.append(dict(system=system, id=qid, domain=items[qid]['domain'], label=int(label >= 1),
                                 question=items[qid]['question'], reference=items[qid]['reference'],
                                 answer=re.sub(r'\s*\[D\d+\]', '', a['answer'])))

    def judge(args):
        name, row = args
        prompt = RUBRICS[name].format(question=row['question'], gold=row['reference'][:5000], pred=row['answer'][:6000])
        key = ev.digest('calib', name, prompt)
        hit = store.get(key)
        if hit is None:
            text = ev.generate(ev.chatml(bj.SYSTEM, prompt), dict(bj.OPTIONS, num_predict=450)).get('response', '')
            found = _V.findall(text)
            hit = dict(key=key, correct=bool(found) and found[-1].upper() == 'CORRECT', text=text[-700:])
            store.put(hit)
        return name, row['system'], row['id'], hit['correct']

    jobs = [(n, r) for n in RUBRICS for r in rows]
    with ThreadPoolExecutor(2) as pool:
        verdicts = {(n, s, q): c for n, s, q, c in pool.map(judge, jobs)}
    report = {}
    for n in RUBRICS:
        by = {}
        for r in rows:
            v = verdicts[(n, r['system'], r['id'])]
            d = by.setdefault(r['domain'], dict(agree=0, n=0, false_pass=0, false_fail=0))
            d['n'] += 1
            d['agree'] += int(v == bool(r['label']))
            d['false_pass'] += int(v and not r['label'])
            d['false_fail'] += int(not v and r['label'])
        acc = {s: sum(verdicts[(n, s, r['id'])] for r in rows if r['system'] == s and r['domain'] == dom) /
                  max(1, sum(1 for r in rows if r['system'] == s and r['domain'] == dom))
               for s in answers for dom in ('DONES', 'AI')}
        report[n] = dict(by_domain=by, judge_accuracy={k: round(v, 3) for k, v in acc.items()})
        print(n, json.dumps(report[n]))
    strict = {s: {dom: round(sum(r['label'] for r in rows if r['system'] == s and r['domain'] == dom) /
                             max(1, sum(1 for r in rows if r['system'] == s and r['domain'] == dom)), 3)
                  for dom in ('DONES', 'AI')} for s in answers}
    print('strict labels', strict)
    (OUT / 'report.json').write_text(json.dumps(dict(report=report, strict=strict), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
