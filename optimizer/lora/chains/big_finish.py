"""End of the offline queue: pick the RAGTruth strength with the most correct AI dev answers, build and zip v164
(v156 + that steering) if it beats base, and write results/lora/SUMMARY_20NOV.md. CPU only, no network."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
L = ROOT / 'results/lora'
PY = sys.executable


def total(name, tag='routed'):
    f = L / name.replace('.jsonl', f'.{tag}.judged.json')
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding='utf-8'))
    per = {}
    for v in d.values():
        per[v['set']] = per.get(v['set'], 0) + v['ok']
    return sum(per.values()), len(d), per, d


rows, judged = [], {}
for name in ['dev_answers_base.jsonl', 'dev_answers_steer_cv_m0.5.jsonl', 'dev_answers_steer_rt_m0.25.jsonl',
             'dev_answers_steer_rt_m0.5.jsonl', 'dev_answers_steer_rt_m1.0.jsonl', 'dev_answers_steer_r2cv_m0.5.jsonl']:
    for tag in ('routed', 'strict'):
        t = total(name, tag)
        if t:
            rows.append((name, tag, t[0], t[1], t[2]))
            judged[(name, tag)] = t[3]
base = judged.get(('dev_answers_base.jsonl', 'routed'), {})
lines = ['# Offline queue results, 20 Nov (written automatically)', '',
         'AI dev questions judged correct (samples25 / scidqa60 / spiqaB60). base = v156 answers. routed = usual judge,',
         'strict = second, stricter judge. Live rule: dev ties have lost live (v159, v161 both -9/210 at 65.24).', '',
         '| answers | judge | correct | of | by set | public samples vs base |', '|---|---|---|---|---|---|']
for name, tag, c, n, per in rows:
    d = judged[(name, tag)]
    b = judged.get(('dev_answers_base.jsonl', tag), base)
    g = sorted(k for k in d if k.startswith('sample') and d[k]['ok'] and k in b and not b[k]['ok'])
    lo = sorted(k for k in d if k.startswith('sample') and not d[k]['ok'] and k in b and b[k]['ok'])
    lines.append(f'| {name} | {tag} | {c} | {n} | {per} | +{g} -{lo} |')
best = None
bt = total('dev_answers_base.jsonl')
for m in ('0.25', '0.5', '1.0'):
    t = total(f'dev_answers_steer_rt_m{m}.jsonl')
    if t and bt and t[0] > bt[0] and (best is None or t[0] > best[1]):
        best = (m, t[0])
lines.append('')
if best:
    m = best[0]
    dst = ROOT / 'dist/submission_v164_rt_steer_candidate'
    r = subprocess.run([PY, str(ROOT / 'optimizer/make_v159.py'), str(L / 'steer_rt.pt'), m, '--dst', str(dst)],
                       capture_output=True, text=True, cwd=ROOT)
    r2 = subprocess.run([PY, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], capture_output=True, text=True, cwd=ROOT)
    z = dst.with_suffix('.zip')
    if z.exists():
        tgt = ROOT / f'dist/SUBMIT_NEXT_v164_rt_steer_s{m}.zip'
        tgt.write_bytes(z.read_bytes())
        lines.append(f'**Built {tgt.name}**: v156 + RAGTruth steering at strength {m} ({best[1]} vs base {bt[0]} on dev). '
                     f'{(r2.stdout or r2.stderr).strip().splitlines()[-1] if (r2.stdout or r2.stderr) else ""}')
    else:
        lines.append(f'v164 build failed: {r.stderr[-400:]} {r2.stderr[-400:]}')
else:
    lines.append('No RAGTruth strength beat base on dev, so no v164 package was built.')
lines += ['', 'Ready zips in dist/: ' + ', '.join(p.name for p in sorted((ROOT / 'dist').glob('SUBMIT_NEXT_v1[5-6]*.zip')))]
(L / 'SUMMARY_20NOV.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines))
