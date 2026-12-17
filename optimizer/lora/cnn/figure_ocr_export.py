"""Export Florence-2 OCR labels (results/lora/figure/florence.jsonl) to figure_ocr.json for a package's figure_index."""
import json
import os
import re
from collections import defaultdict

out, n = defaultdict(list), 0
for line in open('results/lora/figure/florence.jsonl', encoding='utf-8'):
    r = json.loads(line)
    labs = [re.sub(r'\s+', ' ', x).strip() for x in (r.get('ocr_with_region') or [])]
    labs = [x for x in dict.fromkeys(labs) if len(x) >= 2]
    if not labs:
        continue
    name = os.path.basename(r['pdf'].replace(chr(92), '/'))
    out[name].append(dict(page=r['page'], caption=r['caption'][:80], labels=labs[:60]))
    n += 1
json.dump(out, open('results/lora/figure/figure_ocr.json', 'w', encoding='utf-8'), ensure_ascii=False)
print(n, 'figures', len(out), 'files', os.path.getsize('results/lora/figure/figure_ocr.json') // 1024, 'KB')
