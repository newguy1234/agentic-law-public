"""Collect every dev judgment of 19-20 Nov into results/lora/SUMMARY_20NOV.md (offline, no GPU)."""
import glob
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
logs = sorted(glob.glob(str(ROOT / 'results/lora/titlelock/judge*_log.txt'))) + [
    str(ROOT / f'results/lora/{n}') for n in ('rt_judge_log.txt', 'rt_sweep_judge_log.txt', 'round2/judge_log.txt')]
out = ['# Dev results 19-20 Nov (auto summary, written offline)', '',
       'Totals are judged-correct of 145 AI dev questions (samples25 / scidqa60 / spiqaB60; dones not run).',
       'In each block the first file is the reference the gains/losses are counted against.',
       'v156 = live 69.52. Live rule so far: dev ties have lost live (v159 -9/210); only clear dev gains with no',
       'public-sample loss are worth an upload.', '']
for f in logs:
    p = Path(f)
    if not p.exists():
        out += [f'## {p.relative_to(ROOT)}', 'not run / missing', '']
        continue
    lines = [l.rstrip() for l in p.read_text(encoding='utf-8', errors='replace').splitlines()
             if re.search(r'total \d+/|gains \d+|losses \d+', l)]
    out += [f'## {p.relative_to(ROOT)}', '```', *lines, '```', '']
for z in sorted(glob.glob(str(ROOT / 'dist/SUBMIT_NEXT_v16*.zip'))):
    out.append(f'- ready zip: {Path(z).name} ({Path(z).stat().st_size / 2**20:.0f} MB)')
(ROOT / 'results/lora/SUMMARY_20NOV.md').write_text('\n'.join(out) + '\n', encoding='utf-8')
print('SUMMARY written')
