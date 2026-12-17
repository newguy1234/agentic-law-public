"""Low-level retrieval heuristics as a parameter vector, applied to a cached feature record, plus the coverage fitness.

A policy is a dict of the switches below. `select` mirrors the package's `_select_context_hits` (fusion of query
views, optional library/table/named probes, cross-encoder ordering, named-first, per-paper cap, token budget,
neighbours around the strongest anchors) but reads only the feature store, so one call takes milliseconds.

`coverage` is the fitness: the share of the reference answer's required facts present in the selected text,
numbers (after removing citations and years) and rarity-weighted key terms. On 210 graded answers, context
coverage of reference numbers separated correct from incorrect verdicts (0.83 vs 0.42) and key-term coverage had
AUC 0.66, so it is a cheap proxy for answerability, not the competition score.
"""
from functools import lru_cache
import math
import re

SPACE = dict(
    use_exp=(0, 1), use_intent=(0, 1),
    depth=(30, 60, 120),
    library_k=(0, 4, 8, 16), library_min=(0.3, 0.4, 0.5),
    tables=(0, 5, 10),
    named=('off', 'add', 'first'),
    alpha=(0.0, 0.25, 0.5, 0.75, 1.0),
    cutoff=(30, 60, 90, 120),
    cap=(4, 8, 16, 24),
    budget=(3000, 5000, 7000, 9000),
    nb_depth=(0, 1, 2), nb_anchors=(1, 3, 5),
)
# The packaged configuration (V62/V66: identity on, library off, rerank only, cap 24, 9k budget, depth-1 neighbours
# around 3 anchors). Used as the seed and as the control every evolved policy is compared with.
PACKAGED = dict(use_exp=1, use_intent=0, depth=60, library_k=0, library_min=0.3, tables=0, named='first', alpha=1.0,
                cutoff=60, cap=24, budget=9000, nb_depth=1, nb_anchors=3)


def _rrf(lists, depth):
    scores = {}
    for keys in lists:
        for rank, k in enumerate(keys[:depth], 1):
            scores[k] = scores.get(k, 0.0) + 1.0 / (60 + rank)
    return scores


def select(record, p):
    passages = record['passages']
    lists = record['lists']
    views = ['q'] + (['exp'] if p['use_exp'] and 'exp' in record['views'] else []) + \
            ([v for v in record['views'] if v.startswith('intent')] if p['use_intent'] else [])
    corpus_fusion = _rrf([lists.get(f'corpus:{v}', []) for v in views], p['depth'])
    library_fusion = _rrf([lists.get(f'library:{v}', []) for v in views], p['library_k']) if p['library_k'] else {}
    library_fusion = {k: s for k, s in library_fusion.items() if passages[k]['dense'] >= p['library_min']}
    candidates = dict(corpus_fusion)
    candidates.update(library_fusion)
    for k in lists.get('tables', [])[:p['tables']]:
        candidates.setdefault(k, 0.0)
    named_sources = set()
    if p['named'] != 'off' and record.get('named'):
        named_sources = set(record['named'])
        for k in lists.get('named:corpus', [])[:60] + lists.get('named:library', [])[:60]:
            candidates.setdefault(k, 0.0)
    keys = list(candidates)
    fusion_rank = {k: r for r, k in enumerate(sorted(keys, key=lambda k: -candidates[k]), 1)}
    rerank_rank = {k: r for r, k in enumerate(sorted(keys, key=lambda k: -passages[k]['rerank']), 1)}
    a = p['alpha']
    order = sorted(keys, key=lambda k: -(a / (60 + rerank_rank[k]) + (1 - a) / (60 + fusion_rank[k])))
    order = order[:p['cutoff'] + (2 * p['library_k']) + (120 if named_sources else 0)]
    if p['named'] == 'first' and named_sources:
        order.sort(key=lambda k: passages[k]['source'] not in named_sources)
    selected, used, per_paper, seen, anchors = [], 0, {}, set(), 0

    def take(k, text, tokens, source):
        nonlocal used
        if k in seen or per_paper.get(source, 0) >= p['cap'] or not text.strip() or tokens > p['budget'] - used:
            return False
        selected.append(text)
        seen.add(k)
        per_paper[source] = per_paper.get(source, 0) + 1
        used += tokens
        return True

    for k in order:
        ps = passages[k]
        if not take(k, ps['text'], ps['tokens'], ps['source']):
            continue
        if p['nb_depth'] and anchors < p['nb_anchors'] and ps['kind'] == 'text' and k in record['neighbors']:
            anchors += 1
            for nb in record['neighbors'][k]:
                if abs((nb['position'] or 0) - (ps['position'] or 0)) <= p['nb_depth']:
                    take(nb['key'], nb['text'], nb['tokens'], ps['source'])
    return selected, used


# ---- fitness ---------------------------------------------------------------------------------------------
_CITATION = re.compile(r'\[\d+(?:\s*[,–-]\s*\d+)*\]|\[D\d+\]|\([^()]{0,80}?\b(?:19|20)\d{2}[a-z]?\)|\bet al\.?|\b(?:19|20)\d{2}\b|'
                       r'\b(?:Table|Fig\.?|Figure|Eq\.?|Section|Sec\.)\s*\d+[a-z]?', re.I)
_NUM = re.compile(r'(?<![\w.])\d+(?:[.,]\d+)?(?![\w])')
_WORD = re.compile(r'[a-z][a-z0-9-]{3,}')
_STOP = set('this that with from have been were which their there these those than into also such more most other some only '
            'when where what does used using uses based between about after before while being each both very much many over '
            'under they them then thus therefore however because since make makes made allow allows given give gives paper '
            'model models method methods approach result results show shows shown answer question reference context following '
            'provided specifically particularly important example including include includes data value values number would '
            'could should will can'.split())


def targets(record, df, n_docs):
    """Required facts of one question: reference numbers and rarity-weighted reference key terms not in the question."""
    ref = ' '.join(_CITATION.sub(' ', record['reference']).split())[:600]
    numbers = {x.replace(',', '.') for x in _NUM.findall(ref)}
    numbers = {x for x in numbers if '.' in x or x not in {'0', '1', '2', '3', '4', '5'}}
    qwords = set(_WORD.findall(record['question'].lower()))
    terms = {w: math.log((n_docs + 1) / (df.get(w, 0) + 1)) for w in dict.fromkeys(_WORD.findall(ref.lower()))
             if w not in _STOP and w not in qwords}
    return numbers, terms


def coverage(texts, numbers, terms):
    blob = ' '.join(texts)
    low = blob.lower()
    dotted = blob.replace(',', '.')
    parts = []
    if numbers:
        parts.append(sum(bool(re.search(r'(?<![\d.])' + re.escape(n) + r'(?![\d])', dotted)) for n in numbers) / len(numbers))
    if terms:
        total = sum(terms.values())
        parts.append(sum(w for t, w in terms.items() if t in low) / total if total else 0.0)
    return sum(parts) / len(parts) if parts else 0.0
