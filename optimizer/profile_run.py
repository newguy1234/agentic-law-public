"""Where does a package's non-generation time go? Runs indexing and context building for N questions on CPU with the
embedding and reranker models replaced by stubs (they run on the server GPU), and times each wrapped stage.

    python optimizer/profile_run.py --package dist/submission_v85_notes_protected_candidate --n 10
"""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]
T = defaultdict(float)
C = defaultdict(int)


def timed(obj, name, label=None):
    fn = getattr(obj, name)

    def wrap(*a, **k):
        s = time.time()
        try:
            return fn(*a, **k)
        finally:
            T[label or name] += time.time() - s
            C[label or name] += 1
    setattr(obj, name, wrap)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', required=True)
    ap.add_argument('--corpus', default='data/eval_corpus/public_complete')
    ap.add_argument('--n', type=int, default=10)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.package).resolve()))
    import numpy as np
    import paperdb
    import reranker

    def fake_encode(self, texts):
        T['(embedding calls, stubbed)'] += 0
        C['embedded texts'] += len(texts)
        rng = np.random.default_rng(len(texts))
        v = rng.standard_normal((len(texts), 384)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
    paperdb.PaperDB.embed = fake_encode
    for name in ('rerank', 'rerank_texts'):
        if hasattr(reranker, name):
            def stub(question, items, *a, _n=name, **k):
                C[f'reranked items ({_n})'] += len(items)
                if _n == 'rerank_texts':
                    return [0.0] * len(items)
                top_n = k.get('top_n') if 'top_n' in k else (a[0] if a else None)
                return items[:top_n] if top_n else items
            setattr(reranker, name, stub)
    import main as m
    m.rerank = getattr(reranker, 'rerank', None) or m.rerank
    for name, label in (('_read_file', 'parse PDFs (_read_file)'), ('_figure_notes', 'figure notes'),
                        ('_drop_duplicates', 'drop duplicates'), ('_build_context', 'build context per question'),
                        ('_index_corpus', 'index corpus (total)')):
        timed(m, name, label)
    import tagging
    import terms
    timed(tagging.Tagger, 'tag_all', 'Tagger.tag_all')
    timed(m, 'mine_terms', 'mine_terms')
    timed(paperdb.PaperDB, 'add_paper', 'PaperDB.add_paper')
    timed(paperdb.PaperDB, 'search', 'PaperDB.search')
    timed(paperdb.PaperDB, '_load_bm25', 'BM25 build/load')
    timed(paperdb.PaperDB, '__init__', 'PaperDB open (incl. library)')
    qs = json.loads((ROOT / 'results/evaluator_v2_20261014/dev_samples25.json').read_text(encoding='utf-8'))[:args.n]

    class Tok:  # context building only needs token counting
        def __call__(self, text, **k):
            return {'input_ids': text.split()}

        def encode(self, text, **k):
            return text.split()
    tok = Tok()
    s = time.time()
    m._build_context(qs[0]['question'], args.corpus, tok)  # indexing happens here
    t_index = time.time() - s
    import cProfile
    import pstats
    prof = cProfile.Profile()
    s2 = time.time()
    prof.enable()
    for q in qs[1:]:
        try:
            m._build_context(q['question'], args.corpus, tok)
        except Exception as e:
            print('context failed:', repr(e)[:200])
    prof.disable()
    print(f'indexing + first question {t_index:.0f}s; {len(qs) - 1} further questions {time.time() - s2:.1f}s '
          f'({(time.time() - s2) / max(1, len(qs) - 1):.2f} s/question)')
    pstats.Stats(prof).sort_stats('cumulative').print_stats(35)
    total = time.time() - s
    print(f'total {total:.0f}s for indexing + {len(qs)} questions (CPU, models stubbed)')
    for k, v in sorted(T.items(), key=lambda kv: -kv[1]):
        print(f'  {k:34s} {v:8.1f} s  calls {C[k]}')
    print({k: v for k, v in C.items() if k not in T})


if __name__ == '__main__':
    main()
