"""Topic clusters over passage embeddings, as retrieval features (cluster hypothesis: relevant passages cluster).

k-means (scikit-learn MiniBatchKMeans, available on the server) is fitted on the stored chunk embeddings of the
training corpus index and the bundled library. For each feature-store question, every candidate passage gets:
  csim   cosine between the question embedding and the passage's cluster centroid
  crank  rank of that cluster among all clusters by similarity to the question (0 = best), scaled to [0, 1]
  ctop   1 if the passage's cluster is among the question's three nearest clusters
Results are cached per question so hh_score.py can read them as features.

    python optimizer/clusters.py --k 96 --features results/hh/features results/hh/features_accel
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'results/hh/cluster_features.json.gz'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--k', type=int, default=96)
    ap.add_argument('--features', nargs='+', required=True)
    ap.add_argument('--corpus-index', default=str(ROOT / 'results/hh/index_hh_train.sqlite'))
    ap.add_argument('--accel-index', default=str(ROOT / 'results/hh/index_accel.sqlite'))
    ap.add_argument('--package', default=str(ROOT / 'dist/submission_v67_library_candidate'))
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    sys.path.insert(0, args.package)
    import main as mod
    from sklearn.cluster import MiniBatchKMeans
    started = time.monotonic()
    library = mod.PaperDB(mod.DEFAULT_DB_PATH, in_memory=True, device='cpu')
    stores = {'library': library}
    for name, path in (('corpus', args.corpus_index), ('accel', args.accel_index)):
        db = mod.PaperDB(path, in_memory=True, device='cpu')
        db._model = library.model
        stores[name] = db
    vectors, index = [], {}
    for name, db in stores.items():
        ids, kinds, papers, matrix = db._load_index()
        m = np.asarray(matrix, dtype=np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
        for i, cid in enumerate(ids):
            index[(name, int(cid))] = len(vectors) + i
        vectors.append(m)
    x = np.vstack(vectors)
    km = MiniBatchKMeans(n_clusters=args.k, batch_size=4096, n_init=3, random_state=7).fit(x)
    labels = km.labels_
    centroids = km.cluster_centers_ / (np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True) + 1e-9)
    print(f'clustered {len(x)} chunks into {args.k} topics in {time.monotonic()-started:.0f}s', flush=True)
    out = {}
    for d in args.features:
        source_db = 'accel' if 'accel' in d else 'corpus'
        for path in sorted(Path(d).glob('*.json.gz')):
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                r = json.load(handle)
            q = library.embed([r['question']])[0]
            q = q / (np.linalg.norm(q) + 1e-9)
            sims = centroids @ q
            order = np.argsort(-sims)
            rank = np.empty_like(order)
            rank[order] = np.arange(len(order))
            feats = {}
            for key, p in r['passages'].items():
                db_name = source_db if p['db'] == 'corpus' else 'library'
                row = index.get((db_name, int(key.split(':')[1])))
                if row is None:
                    continue
                c = int(labels[row])
                feats[key] = [float(sims[c]), float(rank[c]) / (args.k - 1), float(rank[c] < 3)]
            out[r['id']] = feats
    with gzip.open(CACHE, 'wt', encoding='utf-8') as handle:
        json.dump(out, handle)
    print(f'cluster features for {len(out)} questions in {time.monotonic()-started:.0f}s -> {CACHE}', flush=True)


if __name__ == '__main__':
    main()
