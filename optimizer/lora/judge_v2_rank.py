"""Re-judge the AI dev answers of every steering / decoding build with judge v2 (binary_judge.grade_v2) and check it
against the live leaderboard. Needs the experiment server (start_olmo32b_fast.ps1).

Live truth (AI part): v156 (base) best; v159 (steer_cv 0.5) and v164 (steer_rt 0.5) about -3 AI questions; v168b
(honest_peak 1.0) about -6. A judge worth selecting with must rank base above those three.

    python optimizer/lora/judge_v2_rank.py
Each build: seed-7 verdicts on all 145 AI questions, then a 3-seed vote on the questions where it and base disagree.
Questions the v2 stress test marks ungradeable (wrong on 2+ known-verdict controls) are left out.
Writes results/judge_v2/rank.json.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
L = ROOT / 'results/lora'
OUT = ROOT / 'results/judge_v2'
sys.path.insert(0, str(ROOT / 'optimizer'))
import binary_judge as bj  # noqa: E402

BUILDS = [  # (name, file, live result of the AI part vs v156)
    ('v156 base', L / 'dev_answers_base.jsonl', 'best'),
    ('v159 steer_cv 0.5', L / 'dev_answers_steer_cv_m0.5.jsonl', '-3 AI'),
    ('v164 steer_rt 0.5', L / 'dev_answers_steer_rt_m0.5.jsonl', '-3 AI'),
    ('v168b honest_peak 1.0', L / 'style/dev_answers_honest_peak_m1.jsonl', '-6 AI'),
    ('gold 0.5', L / 'style/dev_answers_gold_m0.5.jsonl', 'not uploaded'),
    ('adacad', L / 'style/dev_answers_adacad.jsonl', 'not uploaded'),
    ('steer_rt 0.25', L / 'dev_answers_steer_rt_m0.25.jsonl', 'not uploaded'),
    ('steer_rt 1.0', L / 'dev_answers_steer_rt_m1.jsonl', 'not uploaded'),
    ('steer_r2cv 0.5', L / 'dev_answers_steer_r2cv_m0.5.jsonl', 'not uploaded'),
    ('behav 0.5', L / 'dev_answers_behav_m0.5.jsonl', 'not uploaded'),
    ('gated 1.0', L / 'style/dev_answers_gated_m1.jsonl', 'not uploaded'),
    ('honest 1.0', L / 'style/dev_answers_honest_m1.jsonl', 'not uploaded'),
    ('clean steer 0.5', L / 'clean/dev_answers_clean_m0.5.jsonl', 'not uploaded'),
    ('figure 0.5 (figure qs)', L / 'figure/dev/dev_answers_figure_m0.5.jsonl', 'not uploaded'),
    ('figure 1.0 (figure qs)', L / 'figure/dev/dev_answers_figure_m1.jsonl', 'not uploaded'),
    ('gold 0.5 (figure qs)', L / 'figure/dev/dev_answers_goldfig_m0.5.jsonl', 'not uploaded'),
    ('clean 0.5 (figure qs)', L / 'figure/dev/dev_answers_cleanfig_m0.5.jsonl', 'not uploaded'),
    ('star adapter', L / 'dev_answers_reader_adapter_star.jsonl', 'not uploaded (v158)'),
]


def ungradeable():
    p = ROOT / 'results/judge_stress/results.json'  # routed judge = grade_v2 at seed 7
    bad = defaultdict(int)
    for r in json.loads(p.read_text(encoding='utf-8')):
        if r['variant'] != 'repeat' and r['passed'] != r['expect']:
            bad[r['id']] += 1
    return {k for k, n in bad.items() if n >= 2}, p.name


def main():
    OUT.mkdir(exist_ok=True)
    bj.VERDICTS = bj.ev.Store(L / 'verdicts.jsonl')  # the dev verdict cache: seed-7 verdicts are already there
    items = {it['id']: it for it in json.loads((ROOT / 'results/judge_stress/items.json').read_text(encoding='utf-8'))}
    drop, src = ungradeable()
    keep = sorted(k for k in items if k not in drop)
    print(f'{len(drop)} ungradeable questions dropped (from {src}): {sorted(drop)}; {len(keep)} kept', flush=True)
    answers, single = {}, {}
    for name, f, live in BUILDS:
        if not f.exists():
            print(f'missing {f}'); continue
        answers[name] = {r['id']: r['answer'] for r in map(json.loads, open(f, encoding='utf-8')) if r['id'] in items}
        single[name] = {}
        for k in keep:
            it = items[k]
            single[name][k] = bool(bj.grade_v2(it['question'], it['reference'], answers[name].get(k, ''), it['domain'])['correct'])
        print(f'  judged {name}: {sum(single[name].values())}/{len(keep)}', flush=True)
    base = 'v156 base'
    rows = []
    for name, f, live in BUILDS:
        if name not in single:
            continue
        flips = [k for k in keep if single[name][k] != single[base][k]]
        voted_b, voted_x = dict(single[base]), dict(single[name])
        for k in flips:
            it = items[k]
            voted_b[k] = bj.grade_v2_vote(it['question'], it['reference'], answers[base].get(k, ''), it['domain'])['correct']
            voted_x[k] = bj.grade_v2_vote(it['question'], it['reference'], answers[name].get(k, ''), it['domain'])['correct']
        row = dict(build=name, live=live, single=sum(single[name].values()), base_single=sum(single[base].values()),
                   voted=sum(voted_x.values()), base_voted=sum(voted_b.values()), flips=len(flips),
                   gains=[k for k in keep if voted_x[k] and not voted_b[k]],
                   losses=[k for k in keep if voted_b[k] and not voted_x[k]])
        rows.append(row)
        print(f'{name:24} live {live:20} v2 {row["single"]:3} (base {row["base_single"]})  voted {row["voted"]:3} '
              f'(base {row["base_voted"]})  diff {row["voted"] - row["base_voted"]:+d}  flips {len(flips)}', flush=True)
    (OUT / 'rank.json').write_text(json.dumps(dict(dropped=sorted(drop), kept=len(keep), rows=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
