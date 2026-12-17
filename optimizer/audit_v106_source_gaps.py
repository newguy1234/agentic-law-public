"""Diagnostic only: locate reference terms absent from retrieved context but present in named source.

References are used only for offline error analysis, never for candidate retrieval.
"""
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v106_overnight_20261019'
STOP = set('that this these those with from their there which where when what they have were been would could should also only into than then does some more most such because paper authors using used each other both however proposed method model'.split())


def words(s):
    return set(re.findall(r'[a-z][a-z-]{3,}', s.lower())) - STOP


def key(s):
    return re.sub('[^a-z0-9]', '', s.lower())


def main():
    corpus = {}
    for p in (ROOT / 'data/eval_corpus/scidqa').glob('*.md'):
        text = p.read_text(encoding='utf-8')
        corpus[key(text.splitlines()[0].lstrip('# '))] = (p, text)
    df = Counter(w for _, text in corpus.values() for w in words(text))
    rows = json.loads((OUT / 'inventory.json').read_text(encoding='utf-8'))['rows']
    contexts = json.loads((ROOT / 'results/evaluator_v2_20261014/v93/contexts_scidqa60.json').read_text(encoding='utf-8'))
    contexts = {x['id']: x['contexts']['candidate'] for x in contexts}
    findings = []
    for r in rows:
        if r['suite'] != 'scidqa60' or r['ok']:
            continue
        match = re.search(r"In the paper '(.*?)',", r['question'])
        if not match or key(match[1]) not in corpus:
            continue
        p, source = corpus[key(match[1])]
        missing = words(str(r['reference'])) - words(contexts[r['id']])
        recoverable = missing & words(source)
        ranked = sorted(recoverable, key=lambda w: (df[w], w))
        paragraphs = source.split('\n\n')
        best = sorted(paragraphs, key=lambda s: sum(1 / max(df[w], 1) for w in words(s) & recoverable), reverse=True)[:2] if recoverable else []
        findings.append(dict(id=r['id'], question=r['question'], source=str(p.relative_to(ROOT)), reference=r['reference'],
                             recoverable_terms=ranked, absent_terms=sorted(missing-words(source)), diagnostic_passages=best))
    (OUT / 'source_gaps.json').write_text(json.dumps(findings, indent=2, ensure_ascii=False), encoding='utf-8')
    print('Matched failures:', len(findings))
    for r in findings:
        print(r['id'], 'recoverable:', ', '.join(r['recoverable_terms'][:12]))


if __name__ == '__main__':
    main()
