"""Search-method sweep: index each corpus ONCE, then build contexts for every question under several query-side
search variants, in one process. Writes results/evaluator_v2_20261014/sweep_<variant>/contexts_<set>.json, scored with
optimizer/ctx_coverage.py (key-fact coverage of the context; no generation, no judge).

The package is copied to results/search_sweep/pkg and two hooks are patched into its paperdb.search (defaults =
identical behaviour): BM25_W (weight of the BM25 rank in the dense/BM25 reciprocal-rank fusion) and PRF (RM3-style
pseudo-relevance feedback: top terms of the top-ranked BM25 passages added to the query at weight PRF_WEIGHT).

    python optimizer/search_sweep.py --package dist/submission_v121_intents_candidate --sets samples25 dones
"""
import argparse
import importlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
CORPORA = {'samples25': ('data/eval_corpus/public_complete', 'dev_samples25.json'),
           'dones': ('data/eval_corpus/dones_complete', 'dev_dones.json'),
           'spiqaB60': ('data/benchmarks/qasa/pdfs', 'dev_spiqaB60.json'),
           'scidqa60': ('data/eval_corpus/scidqa', 'dev_scidqa60.json')}

HOOK = '''

BM25_W = 1.0  # sweep hook: weight of the BM25 rank in the fusion (1.0 = original)
PRF_DOCS, PRF_TERMS, PRF_WEIGHT = 0, 0, 0.5  # sweep hook: pseudo-relevance feedback (0 = off)
PSEUDO, PSEUDO_W = {}, 0.0  # sweep hook: Query2doc pseudo passage per question, BM25 weight (0 = off)
_INV = {}


def _bm25_query_scores(bm25, query):
    toks = _query_tokens(query)
    s = bm25.get_scores(toks)
    if PSEUDO_W and PSEUDO.get(query):
        ptoks = [t for t in dict.fromkeys(_tokens(PSEUDO[query])) if t not in _QUERY_STOPWORDS]
        s = s + PSEUDO_W * bm25.get_scores(ptoks)
    if not (PRF_DOCS and PRF_TERMS):
        return s
    key = id(bm25)
    if key not in _INV:
        inv = [None] * len(bm25.vocab)
        for t, i in bm25.vocab.items():
            inv[i] = t
        _INV[key] = (inv, bm25.weights.tocsr())
    inv, csr = _INV[key]
    top = np.argsort(-s)[:PRF_DOCS]
    summed = np.asarray(csr[top].sum(axis=0)).ravel()
    have = set(toks)
    extra = []
    for i in np.argsort(-summed):
        t = inv[i]
        if summed[i] <= 0 or len(extra) >= PRF_TERMS:
            break
        if t in have or t in _QUERY_STOPWORDS or len(t) < 3 or t.isdigit():
            continue
        extra.append(t)
    return s + PRF_WEIGHT * bm25.get_scores(extra) if extra else s
'''


def build_pkg(src: Path) -> Path:
    pkg = ROOT / 'results/search_sweep/pkg'
    if pkg.exists():
        shutil.rmtree(pkg)
    shutil.copytree(src, pkg, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'optimizer/isotope_tokens.py', pkg / 'isotope_tokens.py')
    p = pkg / 'paperdb.py'
    s = p.read_text(encoding='utf-8-sig')
    old = 'rrf[np.argsort(-bm25.get_scores(_query_tokens(query)))] += 1 / (60 + np.arange(1, len(ids) + 1))'
    assert s.count(old) == 1, 'fusion anchor'
    s = s.replace(old, 'rrf[np.argsort(-_bm25_query_scores(bm25, query))] += BM25_W / (60 + np.arange(1, len(ids) + 1))')
    s = s.replace('\nclass SparseBM25:', HOOK + '\n\nclass SparseBM25:', 1)
    p.write_text(s, encoding='utf-8')
    return pkg


def variants(pdb):
    base = pdb._query_tokens
    from isotope_tokens import variants as iso

    def s1(q):
        t = base(q)
        extra = [v for x in t for v in iso(x)]
        return t + [v for v in dict.fromkeys(extra) if v not in t]

    def s2(q):
        t = s1(q)
        raw = pdb._tokens(q)
        bridge = [p for x in t if '-' in x for p in x.split('-') if len(p) > 1 and p not in pdb._QUERY_STOPWORDS]
        bridge += [f'{a}-{c}' for a, c in zip(raw, raw[1:])
                   if a not in pdb._QUERY_STOPWORDS and c not in pdb._QUERY_STOPWORDS and '-' not in a + c]
        return t + [x for x in dict.fromkeys(bridge) if x not in t]

    # round 3 (31 Oct): question-template words that v114's English stopword list keeps
    tmpl_wide = frozenset('context paper papers specific specifically regarding described describe describes considering '
                          'according terms mentioned discussed provide provided particular particularly explain stated'.split())
    tmpl_narrow = frozenset('context paper specific specifically regarding according considering described'.split())

    def s15(q):
        return [t for t in base(q) if t not in tmpl_wide]

    def s16(q):
        return [t for t in base(q) if t not in tmpl_narrow]

    tmpl_safe = frozenset('specific specifically regarding described describe describes considering according '
                          'mentioned discussed terms'.split())
    in_ctx = re.compile(r'\bin the context of\b', re.I)

    def s17(q):  # keep "paper" (named-paper questions); drop "context" only in the phrase "in the context of"
        return [t for t in base(in_ctx.sub(' ', q)) if t not in tmpl_safe]

    return {'S0': dict(qt=base), 'S1': dict(qt=s1), 'S2': dict(qt=s2), 'S15': dict(qt=s15), 'S16': dict(qt=s16),
            'S17': dict(qt=s17),
            'S3': dict(qt=base, prf=(10, 10, 0.5)), 'S4': dict(qt=base, w=2.0), 'S5': dict(qt=base, w=0.5),
            'S6': dict(qt=s2, prf=(10, 10, 0.5)),
            'S7': dict(qt=base, pseudo=0.2), 'S8': dict(qt=base, pseudo=0.5),
            # round 2: tune the S3 winner
            'S9': dict(qt=base, prf=(10, 10, 0.5), w=2.0), 'S10': dict(qt=base, prf=(5, 10, 0.5)),
            'S11': dict(qt=base, prf=(20, 10, 0.5)), 'S12': dict(qt=base, prf=(10, 20, 0.3)),
            'S13': dict(qt=base, prf=(10, 10, 1.0)), 'S14': dict(qt=base, prf=(10, 5, 0.5))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--sets', nargs='+', default=list(CORPORA))
    ap.add_argument('--only', nargs='*')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    pkg = build_pkg(ROOT / args.package if not args.package.is_absolute() else args.package)
    sys.path.insert(0, str(pkg))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    mod = importlib.import_module('main')
    pdb = importlib.import_module('paperdb')
    vs = variants(pdb)
    if args.only:
        vs = {k: v for k, v in vs.items() if k in args.only}
    for s in args.sets:
        corpus, qfile = CORPORA[s]
        rows = json.loads((E / qfile).read_text(encoding='utf-8'))
        corpus_dir = str((ROOT / corpus).resolve())
        mod._cache.clear()
        t0 = time.time()
        mod._retrievers(corpus_dir)  # index once per corpus
        print(f'{s}: indexed in {time.time() - t0:.0f}s', flush=True)
        for name, v in vs.items():
            pdb._query_tokens = v['qt']
            mod._CONTEXT_SELECTION_CACHE.clear()  # per-question selection cache would replay the previous variant
            pdb.BM25_W = v.get('w', 1.0)
            pdb.PRF_DOCS, pdb.PRF_TERMS, pdb.PRF_WEIGHT = v.get('prf', (0, 0, 0.5))
            pdb.PSEUDO_W = v.get('pseudo', 0.0)
            if pdb.PSEUDO_W and not pdb.PSEUDO:
                pdb.PSEUDO.update(json.loads((ROOT / 'results/search_sweep/pseudo_docs.json').read_text(encoding='utf-8')))
            t1 = time.time()
            out = []
            for r in rows:
                ctx = mod._build_context(r['question'], corpus_dir, tok)
                out.append(dict(r, contexts=dict(candidate=ctx), context_tokens=len(tok(ctx, add_special_tokens=False)['input_ids'])))
            d = E / f'sweep_{name}'
            d.mkdir(parents=True, exist_ok=True)
            (d / f'contexts_{s}.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
            print(f'  {s} {name}: {len(out)} contexts in {time.time() - t1:.0f}s', flush=True)


if __name__ == '__main__':
    main()
