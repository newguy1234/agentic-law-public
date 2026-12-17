"""Inventory saved score fields without treating different metrics as comparable."""
import csv
import json
import re
import sqlite3
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/score_inventory_20261011'
OUT.mkdir(exist_ok=True)
metric = re.compile(r'score|accuracy|fitness|recall|coverage|hit|auroc|correct|reward|val_best|val_seed', re.I)
rows, summaries, errors = [], [], []


def visit(value, path, file):
    if isinstance(value, dict):
        for k, v in value.items():
            visit(v, path + [str(k)], file)
    elif isinstance(value, list):
        for i, v in enumerate(value):
            visit(v, path + [str(i)], file)
    elif isinstance(value, (int, float)) and any(metric.search(p) for p in path):
        row = (file, '.'.join(path), value)
        rows.append(row)
        if not any(p.isdigit() for p in path) and not any(p in {'per_question', 'question_results'} for p in path):
            summaries.append(row)


for p in sorted((ROOT / 'results').rglob('*')):
    if p.suffix not in {'.json', '.jsonl'} or not p.is_file():
        continue
    rel = p.relative_to(ROOT).as_posix()
    if any(part in {'score_inventory_20261011', 'remote_gpu_stage_20261011'} for part in p.parts):
        continue  # Generated output and duplicate staged inputs are not additional runs.
    try:
        raw = p.read_text(encoding='utf-8-sig')
        if p.suffix == '.jsonl':
            for i, line in enumerate(raw.splitlines()):
                if line.strip():
                    visit(json.loads(line), [str(i)], rel)
        else:
            visit(json.loads(raw), [], rel)
    except Exception as exc:
        errors.append({'file': rel, 'error': str(exc)})

for name, data in [('all_numeric_scores.csv', rows), ('aggregate_scores.csv', summaries)]:
    with (OUT / name).open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['file', 'metric_path', 'value'])
        writer.writerows(data)

artifacts = []
for p in sorted((ROOT / 'dist').glob('submission*.zip')):
    with zipfile.ZipFile(p) as z:
        contents = z.infolist()
        artifacts.append({'file': p.name, 'compressed_bytes': p.stat().st_size,
                          'uncompressed_bytes': sum(i.file_size for i in contents),
                          'files': len(contents), 'assets': {i.filename: i.file_size for i in contents
                          if i.filename.endswith(('papers.db', 'model.safetensors', 'system_prompt.txt'))}})
db_counts = {}
for p in sorted((ROOT / 'dist').glob('*/papers.db')):
    if not p.parent.name.startswith('submission'):
        continue
    with sqlite3.connect(p.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        db_counts[p.parent.name] = dict(zip(['papers', 'chunks'], conn.execute(
            'SELECT (SELECT COUNT(*) FROM papers), (SELECT COUNT(*) FROM chunks)').fetchone()))
(OUT / 'artifacts.json').write_text(json.dumps(artifacts, indent=2), encoding='utf-8')
(OUT / 'database_counts.json').write_text(json.dumps(db_counts, indent=2), encoding='utf-8')
(OUT / 'read_errors.json').write_text(json.dumps(errors, indent=2), encoding='utf-8')
print(json.dumps({'numeric_score_fields': len(rows), 'aggregate_fields': len(summaries),
                  'read_errors': errors, 'database_counts': db_counts}, indent=2))
