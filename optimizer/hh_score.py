"""Generative hyper-heuristic: evolve the passage-scoring function itself, per requirement class.

Each candidate passage gets runtime-computable features (no reference answer is used):
  rerank, dense     cross-encoder and embedding scores, standardised within the question
  fusion, bestrank  reciprocal-rank fusion over the query views, and the best single-view rank
  table, unit       passage is a table; passage holds a number followed by a unit the requirement list asks for
  numdens           numbers per 100 tokens
  qoverlap          share of the question's content words found in the passage
  paper             the passage's paper's best cross-encoder score (standardised): concentrate on strong papers
  library, named    passage comes from the bundled library; from a paper the question names
  length            log token count
A class policy is a weight vector over these features plus a per-paper cap; passages are packed greedily into the
9k budget with depth-1 neighbours around the first three anchors (as packaged). Weights are evolved with a
(mu, lambda) evolution strategy with self-adapted step size; fitness is domain-balanced required-fact coverage
(hh_policy.coverage). Reported: repeated 5-fold held-out coverage against the packaged policy and against
cross-encoder-only scoring, and transfer to a benchmark never used for evolution (Accel-IR).

    python optimizer/hh_score.py --features results/hh/features --external results/hh/features_accel --out results/hh/score
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import random
import re
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy as hp
import hh_search as hs
import units as unitlib
import measurements

_RECORDS = None


def _records():
    global _RECORDS
    if _RECORDS is None:
        import gzip
        with gzip.open(measurements.CACHE, 'rt', encoding='utf-8') as handle:
            _RECORDS = json.load(handle)
    return _RECORDS

# Passage capability labels: what a passage can supply, matched against what the question requires.
_QFILE = Path(__file__).resolve().parents[1] / 'data/requirements/quantities.json'
UNIT_QUANTITY = {}
for _name, _spec in json.loads(_QFILE.read_text(encoding='utf-8')).items():
    if not _name.startswith('_'):
        for _u in _spec['units']:
            _c = unitlib.canonical_unit(_u)
            if _c:
                UNIT_QUANTITY.setdefault(_c, _name)
CAPABILITY = {
    'comparison': re.compile(r'\b(whereas|while|than|unlike|in contrast|compared (?:to|with)|outperform\w*|superior|inferior|differ\w*|versus|vs\.?)\b', re.I),
    'mechanism': re.compile(r'\b(because|due to|leads? to|caus\w+|results? in|so that|therefore|thus|hence|mechanism|responsible for|owing to)\b', re.I),
    'definition': re.compile(r'\b(is defined as|refers to|is called|denotes|is known as|we define|stands for|is the [a-z]+ (?:of|that|which))\b', re.I),
    'procedure': re.compile(r'(=|\b(first|then|next|finally|step|procedure|algorithm|computed as|calculated (?:as|from|using)|we (?:use|apply|compute)))\b', re.I),
}
from requirement_list import requirement_list
from requirements import load_predictor

FEATURES = ('rerank', 'dense', 'fusion', 'bestrank', 'table', 'unit', 'numdens', 'qoverlap', 'paper', 'library', 'named', 'length',
            'qmatch', 'tmatch', 'pmatch', 'mmatch')
CAPS = (8, 16, 24)
BUDGET = 9000
DROP = set()   # features held at weight 0 (e.g. ones the package cannot compute cheaply)
_NUM = re.compile(r'(?<![\w.])\d+(?:[.,]\d+)?')
_QWORD = re.compile(r'[a-z][a-z0-9-]{3,}')


def prepare(record, predictor):
    """Candidate keys and an (n, len(FEATURES)) feature matrix for one question."""
    p = record['passages']
    lists = record['lists']
    views = [v for v in record['views']]
    fusion, best = {}, {}
    for v in views:
        for rank, k in enumerate(lists.get(f'corpus:{v}', [])[:120], 1):
            fusion[k] = fusion.get(k, 0.0) + 1 / (60 + rank)
            best[k] = max(best.get(k, 0.0), 1 / (60 + rank))
        for rank, k in enumerate(lists.get(f'library:{v}', [])[:16], 1):
            fusion[k] = fusion.get(k, 0.0) + 1 / (60 + rank)
            best[k] = max(best.get(k, 0.0), 1 / (60 + rank))
    keys = list(dict.fromkeys(list(fusion) + lists.get('tables', []) + lists.get('named:corpus', []) + lists.get('named:library', [])))
    req = requirement_list(record['question'], predictor)
    need_quantity = req['quantity'] if req['needs_value'] else None
    need_types = [k for k, on in (('comparison', req['needs_comparison']), ('mechanism', req['needs_mechanism']),
                                  ('definition', req['type'] == 'factual' and not req['needs_value']),
                                  ('procedure', req['needs_calculation'] or req['type'] == 'procedural')) if on]
    units = [u for u in req['units'] if u] if req['needs_value'] else []
    unit_re = re.compile(r'\d\s*(?:' + '|'.join(re.escape(u) for u in units) + r')(?![A-Za-z])') if units else None
    qwords = {w for w in _QWORD.findall(record['question'].lower()) if w not in hp._STOP}
    named = set(record.get('named') or [])
    paper_best = {}
    for k in keys:
        paper_best[p[k]['source']] = max(paper_best.get(p[k]['source'], -1e9), p[k]['rerank'])
    caps = {}
    for k in keys:
        text = p[k]['text']
        found = {UNIT_QUANTITY.get(u) for _, u, _ in unitlib.find_quantities(text[:3000])}
        q_ok = float(need_quantity in found) if need_quantity else 0.0
        t_ok = sum(bool(CAPABILITY[n].search(text)) for n in need_types) / len(need_types) if need_types else 0.0
        caps[k] = (q_ok, t_ok)
    target = measurements.question_target(record['question'])
    recs = _records()
    mm = {k: measurements.match(recs.get(measurements.key(p[k]['text']), []), target) for k in keys}
    paper_caps = {}
    for k in keys:
        paper_caps.setdefault(p[k]['source'], []).append(caps[k][0] + caps[k][1])
    rows = []
    for k in keys:
        ps = p[k]
        text = ps['text']
        low = text.lower()
        rows.append([ps['rerank'], ps['dense'], fusion.get(k, 0.0), best.get(k, 0.0), float(ps['table']),
                     float(bool(unit_re and unit_re.search(text))), 100 * len(_NUM.findall(text)) / max(ps['tokens'], 1),
                     sum(w in low for w in qwords) / max(len(qwords), 1), paper_best[ps['source']],
                     float(ps['db'] == 'library'), float(ps['source'] in named), math.log(max(ps['tokens'], 1)),
                     caps[k][0], caps[k][1], sum(paper_caps[ps['source']]) / len(paper_caps[ps['source']]), mm[k]])
    x = np.asarray(rows, dtype=np.float64) if rows else np.zeros((0, len(FEATURES)))
    for j in (0, 1, 2, 3, 6, 8, 11, 14):   # standardise continuous features within the question
        col = x[:, j]
        if len(col) > 1 and col.std() > 0:
            x[:, j] = (col - col.mean()) / col.std()
        else:
            x[:, j] = 0.0
    return keys, x


def pack(record, keys, x, weights, cap):
    p = record['passages']
    order = np.argsort(-(x @ weights)) if len(keys) else []
    selected, used, per_paper, seen, anchors = [], 0, {}, set(), 0

    def take(k, text, tokens, source):
        nonlocal used
        if k in seen or per_paper.get(source, 0) >= cap or not text.strip() or tokens > BUDGET - used:
            return False
        selected.append(text)
        seen.add(k)
        per_paper[source] = per_paper.get(source, 0) + 1
        used += tokens
        return True
    for i in order:
        k = keys[i]
        ps = p[k]
        if not take(k, ps['text'], ps['tokens'], ps['source']):
            continue
        if anchors < 3 and ps['kind'] == 'text' and k in record['neighbors']:
            anchors += 1
            for nb in record['neighbors'][k]:
                if abs((nb['position'] or 0) - (ps['position'] or 0)) <= 1:
                    take(nb['key'], nb['text'], nb['tokens'], ps['source'])
    return selected


def load(features, predictor=None):
    records, classes = hs.load(features)
    predictor = predictor or load_predictor()
    for r in records:
        r['_keys'], r['_x'] = prepare(r, predictor)
    return records, classes


def fitness(records, classes, genome, single):
    by_domain = {}
    for r in records:
        w, cap = genome['all' if single else classes[r['id']]]
        by_domain.setdefault(r['domain'], []).append(hp.coverage(pack(r, r['_keys'], r['_x'], np.asarray(w), cap), r['_numbers'], r['_terms']))
    return sum(sum(v) / len(v) for v in by_domain.values()) / len(by_domain)


def evolve(records, classes, single, rng, generations=40, mu=6, lam=24):
    labels = ['all'] if single else sorted(set(classes.values()))   # every class, even if absent from this training split
    base = ([1.0] + [0.0] * (len(FEATURES) - 1), 24)   # cross-encoder only, as packaged
    parents = [({c: base for c in labels}, 0.3)]
    for _ in range(mu - 1):
        parents.append(({c: ([1.0] + [0.0 if f in DROP else rng.gauss(0, 0.3) for f in FEATURES[1:]], rng.choice(CAPS)) for c in labels}, 0.3))
    scored = [(fitness(records, classes, g, single), g, s) for g, s in parents]
    for _ in range(generations):
        children = []
        for _ in range(lam):
            _, g, s = scored[rng.randrange(min(mu, len(scored)))]
            s2 = s * math.exp(0.3 * rng.gauss(0, 1))   # self-adapted step size
            child = {c: ([0.0 if FEATURES[i] in DROP else wi + rng.gauss(0, s2) for i, wi in enumerate(w)], cap if rng.random() > 0.15 else rng.choice(CAPS)) for c, (w, cap) in g.items()}
            children.append((fitness(records, classes, child, single), child, s2))
        scored = sorted(scored[:1] + children, key=lambda t: -t[0])[:mu]   # (mu, lambda) with one elite kept
    return scored[0][1], scored[0][0]


def run_fold(job):
    features, repeat, fold, folds, generations, drop = job
    DROP.update(drop)
    records, classes = load(features)
    rng = random.Random(1000 + repeat)
    ids = [r['id'] for r in records]
    rng.shuffle(ids)
    fold_of = {qid: i % folds for i, qid in enumerate(ids)}
    train = [r for r in records if fold_of[r['id']] != fold]
    test = [r for r in records if fold_of[r['id']] == fold]
    labels = sorted({classes[r['id']] for r in records})
    row = dict(repeat=repeat, fold=fold)
    base = ([1.0] + [0.0] * (len(FEATURES) - 1), 24)
    row['rerank_only'] = fitness(test, classes, {'all': base}, True)
    row['packaged'] = sum(sum(v) / len(v) for v in _by_domain(test, lambda r: hp.coverage(hp.select(r, hp.PACKAGED)[0], r['_numbers'], r['_terms'])).values()) / 2
    for name, single in (('single', True), ('per_class', False)):
        genome, train_fit = evolve(train, classes, single, random.Random(rng.random()), generations)
        row[name] = fitness(test, classes, genome, single)
        row[name + '_train'] = train_fit
    return row


def _by_domain(records, f):
    out = {}
    for r in records:
        out.setdefault(r['domain'], []).append(f(r))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', type=Path, required=True)
    ap.add_argument('--external', type=Path)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--generations', type=int, default=40)
    ap.add_argument('--folds', type=int, default=5)
    ap.add_argument('--repeats', type=int, default=2)
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--drop', nargs='*', default=[], choices=FEATURES)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    DROP.update(args.drop)
    jobs = [(str(args.features), rep, fold, args.folds, args.generations, tuple(args.drop)) for rep in range(args.repeats) for fold in range(args.folds)]
    rows = []
    with ProcessPoolExecutor(max_workers=min(len(jobs), args.workers)) as pool:
        for row in pool.map(run_fold, jobs):
            rows.append(row)
            print(f"repeat {row['repeat']} fold {row['fold']}: held-out packaged {row['packaged']:.4f} rerank-only {row['rerank_only']:.4f} "
                  f"single {row['single']:.4f} per-class {row['per_class']:.4f} ({time.monotonic()-started:.0f}s)", flush=True)
    mean = lambda k: sum(r[k] for r in rows) / len(rows)
    summary = dict(folds=len(rows), held_out={k: mean(k) for k in ('packaged', 'rerank_only', 'single', 'per_class')},
                   single_beats_packaged=sum(r['single'] > r['packaged'] for r in rows),
                   per_class_beats_packaged=sum(r['per_class'] > r['packaged'] for r in rows),
                   per_class_beats_single=sum(r['per_class'] > r['single'] for r in rows))
    records, classes = load(args.features)
    for name, single in (('single', True), ('per_class', False)):
        genome, fit = evolve(records, classes, single, random.Random(11), args.generations)
        summary[f'final_{name}'] = dict(fitness=fit, genome={c: dict(weights=dict(zip(FEATURES, (round(v, 3) for v in w))), cap=cap)
                                                            for c, (w, cap) in genome.items()})
        if args.external:
            ext, ext_classes = load(args.external)
            ext_genome = {c: genome.get(c, genome.get('all', ([1.0] + [0.0] * (len(FEATURES) - 1), 24))) for c in set(ext_classes.values()) | {'all'}}
            packaged_ext = sum(sum(v) / len(v) for v in _by_domain(ext, lambda r: hp.coverage(hp.select(r, hp.PACKAGED)[0], r['_numbers'], r['_terms'])).values()) / len(_by_domain(ext, lambda r: 0))
            summary[f'external_{name}'] = dict(evolved=fitness(ext, ext_classes, ext_genome, single), packaged=packaged_ext, n=len(ext))
    summary['seconds'] = time.monotonic() - started
    (args.out / 'summary.json').write_text(json.dumps(summary, indent=1), encoding='utf-8')
    (args.out / 'folds.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith('final_')}, indent=1), flush=True)


if __name__ == '__main__':
    main()
