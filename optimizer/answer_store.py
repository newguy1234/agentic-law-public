"""Collect every stored package answer (results/package_eval/<set>/results_*.json) into one table,
results/answer_store.jsonl: one row per (set, question, package) with the verdict and answer, plus a per-question
summary of how often each was answered correctly. Rerun after new evaluations; rows are deduplicated."""
import glob
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
rows, seen = [], set()
for f in sorted(glob.glob(str(ROOT / 'results/package_eval/*/results_*.json'))):
    s = Path(f).parent.name
    for pkg, v in json.loads(Path(f).read_text(encoding='utf-8')).items():
        for qid, a in v.get('answers', {}).items():
            k = (s, qid, pkg, a['answer'])
            if k in seen:
                continue
            seen.add(k)
            rows.append(dict(set=s, id=qid, package=pkg, ok=a['ok'], tokens=a.get('tokens'), answer=a['answer'],
                             source=Path(f).name))
(ROOT / 'results/answer_store.jsonl').write_text('\n'.join(json.dumps(r, ensure_ascii=False) for r in rows) + '\n',
                                                 encoding='utf-8')
per = defaultdict(list)
for r in rows:
    per[(r['set'], r['id'])].append(r['ok'])
never = sorted(k for k, v in per.items() if not any(v))
always = sum(1 for v in per.values() if all(v))
print(f'{len(rows)} answers, {len(per)} questions: {always} always right, {len(never)} never right, '
      f'{len(per) - always - len(never)} flip between packages')
(ROOT / 'results/answer_store_never_right.txt').write_text('\n'.join(f'{s}\t{q}' for s, q in never) + '\n',
                                                           encoding='utf-8')
