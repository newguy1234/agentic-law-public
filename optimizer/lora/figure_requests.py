"""Training requests for figure steering, from SPIQA test-C (QASPER papers with full text, figure/table captions and
expert free-form answers; dev uses SPIQA test-B, so no overlap).

Only questions whose evidence includes a figure or table. Each request looks like a package AI request: the dev system
prompt, "Question: In the paper '<title>', <q>" and a context of [D1]-style passages: the captions of the paper's
figures and tables that BM25 ranks highest for the question, then the best paragraphs, up to ~20k characters
(dev requests are ~21k). The expert answer is the reference.

    python optimizer/lora/figure_requests.py      # CPU -> results/lora/figure/prompts.jsonl
"""
import ast
import json
import random
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/lora/figure'
TOK = re.compile(r'[a-z0-9]+')


def lit(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    system = None
    for l in open(ROOT / 'results/lora/dev_prompts.jsonl', encoding='utf-8'):
        r = json.loads(l)
        if r['id'].startswith('spiqaB'):
            system, max_new = r['messages'][0]['content'], r['max_new_tokens']
            break
    dev_titles = {json.loads(l)['messages'][1]['content'].split("'")[1].lower()
                  for l in open(ROOT / 'results/lora/dev_prompts.jsonl', encoding='utf-8') if "paper '" in l}
    data = json.loads((ROOT / 'data/benchmarks/spiqa/SPIQA_testC.json').read_text(encoding='utf-8'))
    rows = []
    for pid, p in data.items():
        title = p['paper_title'].strip()
        if title.lower() in dev_titles:
            continue
        paras = [para for sec in lit(p['full_text']) for para in (sec.get('paragraphs') or []) if len(para) > 80]
        caps = [f['caption'] for f in lit(p['figures_and_tables']) if f.get('caption')]
        if not paras:
            continue
        qs, ans = lit(p['question']), lit(p['answer'])
        figs, tabs = lit(p['Is_figure_in_evidence']), lit(p['Is_table_in_evidence'])
        for n, q in enumerate(qs):
            if not (figs[n] or tabs[n]):
                continue
            a = ans[n]
            if a.get('unanswerable'):
                continue
            ref = (a.get('free_form_answer') or '').strip() or '; '.join(a.get('extractive_spans') or []).strip()
            if len(ref.split()) < 4:
                continue
            qt = TOK.findall(q.lower())
            cap_rank = sorted(caps, key=lambda c: -BM25Okapi([TOK.findall(x.lower()) for x in caps]).get_scores(qt)[caps.index(c)])
            bm = BM25Okapi([TOK.findall(x.lower()) for x in paras])
            sc = bm.get_scores(qt)
            para_rank = [paras[i] for i in sorted(range(len(paras)), key=lambda i: -sc[i])]
            blocks, size = [], 0
            for text in cap_rank[:3] + para_rank:
                b = f'[D1] {title}\n{text}'
                if size + len(b) > 20000:
                    break
                blocks.append(b); size += len(b) + 2
            user = f"Question: In the paper '{title}', {q}\n\nContext:\n" + '\n\n'.join(blocks)
            rows.append(dict(id=f'figC_{pid}_{n}', set='figtrain', question=f"In the paper '{title}', {q}", reference=ref,
                             figure=bool(figs[n]), messages=[dict(role='system', content=system), dict(role='user', content=user)],
                             max_new_tokens=max_new))
    random.Random(11).shuffle(rows)
    with open(OUT / 'prompts.jsonl', 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(f'{len(rows)} requests ({sum(r["figure"] for r in rows)} with a figure in the evidence) -> {OUT / "prompts.jsonl"}')


if __name__ == '__main__':
    main()
