"""List wrong answers whose context already holds the reference's key facts (answer-side misses), with coverage.

    python optimizer/answer_side_misses.py <set> <contexts_folder> <results_json> <package_name>
"""
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy  # noqa: E402
from ctx_coverage import E, _W  # noqa: E402

s, folder, res, pkg = sys.argv[1:5]
items = {it['id']: it for it in json.loads((E / folder / f'contexts_{s}.json').read_text(encoding='utf-8'))}
ans = json.loads(Path(res).read_text(encoding='utf-8'))[pkg]['answers']
df = Counter()
for it in items.values():
    df.update(set(_W.findall(it['contexts']['candidate'].lower())))
out = []
for qid, a in ans.items():
    it = items[qid]
    nums, terms = hh_policy.targets(it, df, len(items))
    cov = hh_policy.coverage([it['contexts']['candidate']], nums, terms)
    out.append((qid, a['ok'], cov))
wrong = sorted([o for o in out if not o[1]], key=lambda o: -o[2])
print(f'{len(wrong)} wrong of {len(out)}; mean coverage wrong {sum(o[2] for o in wrong)/max(1,len(wrong)):.2f}, '
      f'right {sum(o[2] for o in out if o[1])/max(1,len(out)-len(wrong)):.2f}')
for qid, ok, cov in wrong:
    print(f'{qid:28s} cov {cov:.2f}')
