"""Structure-aware retrieval features, tested as fixed-weight ablations against cross-encoder-only ranking.

Per candidate passage (corpus passages only; library passages get neutral values):
  cite_same      the passage's paper is in the citation community of the top-reranked passage's paper
  cite_link      the passage's paper is directly linked by citation to one of the top-3 papers
  cite_isolated  the passage's paper has no citation link to any other corpus paper
  doc_same       the passage's paper is in the same paper-level topic cluster as the top-reranked paper
  causal         (explanation questions) the passage states a cause -> effect relation in a sentence that shares a
                 content word with the question
Also a filter variant: drop corpus passages outside the communities of the top-3 papers (keeping at least 30).

    python optimizer/structure_features.py
"""
import gzip
import json
from pathlib import Path
import re
import sqlite3
import statistics
import sys
import zlib

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hh_policy as hp
import hh_score as hsc
from requirements import load_predictor
from requirement_list import requirement_list

ROOT = Path(__file__).resolve().parents[1]
CAUSAL = re.compile(r'\b(?:caus(?:es|ed|e|ing)|lead(?:s)? to|led to|result(?:s|ed)? in|gives? rise to|induc(?:es|ed)|produc(?:es|ed)|'
                    r'drives?|triggers?|prevents?|enables?|allows?|because|due to|owing to|as a result of|responsible for|'
                    r'(?:is|are|was|were) (?:caused|driven|induced|produced|determined|limited) by|therefore|consequently|hence)\b', re.I)
_W = re.compile(r'[a-z][a-z0-9\-]{3,}')


def paper_clusters(index_path, n_clusters=30):
    """Agglomerative clustering of papers on their mean chunk embedding; returns {source: cluster id}."""
    from sklearn.cluster import AgglomerativeClustering
    con = sqlite3.connect(index_path)
    sources = dict(con.execute('SELECT id, source FROM papers'))
    vecs = {}
    import struct
    for pid, emb in con.execute("SELECT paper_id, embedding FROM chunks WHERE kind='text' AND embedding IS NOT NULL"):
        v = np.frombuffer(emb, dtype=np.int8).astype(np.float32) if len(emb) == 384 else np.frombuffer(emb, dtype=np.float32)
        vecs.setdefault(pid, []).append(v / (np.linalg.norm(v) + 1e-9))
    pids = sorted(vecs)
    m = np.stack([np.mean(vecs[p], axis=0) for p in pids])
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    labels = AgglomerativeClustering(n_clusters=min(n_clusters, len(pids)), metric='cosine', linkage='average').fit_predict(m)
    return {sources[p]: int(l) for p, l in zip(pids, labels)}


def structure(record, keys, graph, communities, clusters, explanation):
    p = record['passages']
    order = sorted(range(len(keys)), key=lambda i: -p[keys[i]]['rerank'])
    top_sources = []
    for i in order:
        s = p[keys[i]]['source']
        if p[keys[i]]['db'] == 'corpus' and s not in top_sources:
            top_sources.append(s)
        if len(top_sources) == 3:
            break
    top_comm = {communities.get(s) for s in top_sources} - {None}
    top1 = top_sources[0] if top_sources else None
    linked = set()
    for s in top_sources:
        linked |= graph.get(s, set())
    qwords = {w for w in _W.findall(record['question'].lower()) if w not in hp._STOP}
    feats = np.zeros((len(keys), 5))
    for i, k in enumerate(keys):
        ps = p[k]
        if ps['db'] == 'corpus':
            s = ps['source']
            feats[i, 0] = float(top1 is not None and communities.get(s) is not None and communities.get(s) == communities.get(top1))
            feats[i, 1] = float(s in linked)
            feats[i, 2] = float(not graph.get(s))
            feats[i, 3] = float(top1 is not None and clusters.get(s) is not None and clusters.get(s) == clusters.get(top1))
        if explanation:
            for sentence in re.split(r'(?<=[.!?])\s+', ps['text']):
                if CAUSAL.search(sentence) and qwords & set(_W.findall(sentence.lower())):
                    feats[i, 4] = 1.0
                    break
    return feats, top_comm


def main():
    pred = load_predictor()
    i_rr = hsc.FEATURES.index('rerank')
    setups = [('results/hh/features', 'results/hh/citations_hh_train.json', 'results/hh/index_hh_train.sqlite'),
              ('results/hh/features_accel', 'results/hh/citations_accel.json', 'results/hh/index_accel.sqlite')]
    variants = {'rerank only': {}, '+cite_same 0.5': {0: 0.5}, '+cite_same 1': {0: 1.0}, '+cite_link 0.5': {1: 0.5},
                '-isolated 0.5': {2: -0.5}, '+doc_same 0.5': {3: 0.5}, '+causal 0.5': {4: 0.5}, '+causal 1': {4: 1.0},
                'community filter': 'filter'}
    report = {}
    for store, cite_file, index in setups:
        import citation_graph
        built = citation_graph.build(index)
        communities = built['source_community']
        adjacency = {s: set(v) for s, v in built['adjacency'].items()}
        clusters = paper_clusters(index)
        records, classes = hsc.load(store, pred)
        fam = {}
        for r in records:
            if not r['_keys']:
                continue
            req = requirement_list(r['question'], pred)
            feats, top_comm = structure(r, r['_keys'], adjacency, communities, clusters, req['needs_mechanism'])
            res = {}
            for name, spec in variants.items():
                x2 = r['_x'].copy()
                keys = r['_keys']
                if spec == 'filter':
                    keep = [i for i, k in enumerate(keys) if r['passages'][k]['db'] != 'corpus' or communities.get(r['passages'][k]['source']) in top_comm
                            or not top_comm]
                    if len(keep) < 30:
                        keep = list(range(len(keys)))
                    keys = [keys[i] for i in keep]
                    x2 = x2[keep]
                else:
                    for j, w in spec.items():
                        x2[:, i_rr] = x2[:, i_rr] + w * feats[:, j]
                w = np.zeros(len(hsc.FEATURES))
                w[i_rr] = 1.0
                res[name] = hp.coverage(hsc.pack(r, keys, x2, w, 24), r['_numbers'], r['_terms'])
            fam.setdefault(f"{r['family']} ({r['domain']})", []).append(res)
        print(f'\n{store}: {len(communities)} papers in citation communities')
        print(f"{'family':22s}" + ''.join(f'{n:>17s}' for n in variants))
        for f, rows in sorted(fam.items()):
            print(f'{f[:22]:22s}' + ''.join(f"{statistics.mean(x[n] for x in rows):17.3f}" for n in variants) + f'  n={len(rows)}')
            report[f'{store}|{f}'] = {n: statistics.mean(x[n] for x in rows) for n in variants}
    (ROOT / 'results/hh/structure_ablation.json').write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
