"""Context-faithfulness pairs from RAGTruth (Niu et al., ACL 2024, MIT licence; data/external/ragtruth).

RAGTruth has MS MARCO questions with retrieved passages, each answered by six LLMs, and human span labels for
hallucinated content. For a question that has both a clean answer (no labels) and a hallucinated one, the pair is
good = clean, bad = hallucinated, on the same prompt. The prompt is rewritten in the package's own format (system
prompt + "Question / Context / Question (answer this)") so the contrast is read where the reader works.
Lengths are matched (ratio 0.75-1.33) so the direction does not learn "longer" or "shorter".

    python ragtruth_pairs.py results/lora/ragtruth_pairs.jsonl [max_pairs]
Cite in the methodology paper if a build uses it (external public data).
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
D = ROOT / 'data/external/ragtruth'


def family(r):
    m = r['model']
    return 'llama' if m.startswith('llama-2') else 'gpt' if m.startswith('gpt') else None


def listy(r):
    lines = [l.strip() for l in r['response'].splitlines() if l.strip()]
    return sum(l[:1] in '*-•' or l[:2].rstrip('.').isdigit() for l in lines) >= 2


def main(out, n=250):
    system = json.loads(open(ROOT / 'results/lora/dev_prompts.jsonl', encoding='utf-8').readline())['messages'][0]['content']
    src = {json.loads(l)['source_id']: json.loads(l) for l in open(D / 'source_info.jsonl', encoding='utf-8')}
    by = defaultdict(list)
    for r in map(json.loads, open(D / 'response.jsonl', encoding='utf-8')):
        s = src.get(r['source_id'])
        if s and s['task_type'] == 'QA' and r['quality'] == 'good' and 'unable to answer' not in r['response'].lower():
            by[r['source_id']].append(r)
    rng = random.Random(7)
    pairs = []
    for sid in sorted(by):
        clean = [r for r in by[sid] if not r['labels']]
        bad = [r for r in by[sid] if r['labels']]
        best = None
        for c in clean:
            for b in bad:
                # GPT answers are nearly all clean and Llama/Mistral ones carry most hallucinations, so a cross-model
                # pair would teach model style; pair within a family (Llama-2 sizes, GPT-3.5/4) with the same layout
                if family(c) != family(b) or family(c) is None or listy(c) != listy(b):
                    continue
                lc, lb = len(c['response'].split()), len(b['response'].split())
                ratio = lb / max(lc, 1)
                if lc >= 15 and 0.75 <= ratio <= 1.33 and (best is None or abs(ratio - 1) < best[0]):
                    best = (abs(ratio - 1), c, b)
        if not best:
            continue
        info = src[sid]['source_info']
        q = info['question'].strip()
        passages = [p.split(':', 1)[1].strip() for p in info['passages'].split('passage ')[1:] if ':' in p]
        ctx = '\n\n'.join(f'[D{i}] Passage {i}\n{p}' for i, p in enumerate(passages, 1))
        user = f'Question: {q}\n\nContext:\n{ctx}\n\nQuestion (answer this): {q}'
        pairs.append(dict(id=f'ragtruth_{sid}', set='ragtruth', messages=[dict(role='system', content=system),
                          dict(role='user', content=user)], good=best[1]['response'], bad=best[2]['response'],
                          bad_labels=[l['label_type'] for l in best[2]['labels']],
                          models=[best[1]['model'], best[2]['model']]))
    rng.shuffle(pairs)
    pairs = pairs[:int(n)]
    with open(out, 'w', encoding='utf-8') as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + '\n')
    words = lambda k: sum(len(p[k].split()) for p in pairs) / len(pairs)
    print(f'{len(pairs)} pairs (from {len(by)} QA questions) -> {out}; mean words good {words("good"):.0f}, bad {words("bad"):.0f}')


if __name__ == '__main__':
    main(*sys.argv[1:])
