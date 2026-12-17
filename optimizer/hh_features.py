"""Feature store for the retrieval hyper-heuristic: every candidate passage any policy could select, computed once.

For each training question this records, on CPU:
  views     the query texts a policy may use (question, acronym expansion, rule-based intent views)
  lists     ranked passage keys per source: corpus search per view, library search per view, table probe,
            named-paper probes in the corpus and the library
  passages  text, title, source, paper id, position, token count, dense score, cross-encoder score, table flag
  neighbors trimmed adjacent passages around the strongest candidates (depth 2)
A policy (hh_policy.py) then selects and packs from these lists in milliseconds, so a genetic search can score
thousands of policies without re-running retrieval. Reference answers are stored only for fitness, never used here.

    python optimizer/hh_features.py --package dist/submission_v67_library_candidate --corpus data/eval_corpus/hh_train \
        --questions results/hh/questions.json --out results/hh/features
"""
import argparse
import gzip
import importlib
import json
import os
from pathlib import Path
import sys
import time

CORPUS_K = 120      # deepest corpus list any policy may read
LIBRARY_K = 16
TABLE_K = 10
NEIGHBOR_TOP = 15   # neighbours are stored around this many top-reranked text passages
NEIGHBOR_DEPTH = 2


def key(db_name, hit):
    return f"{db_name}:{int(hit['id'])}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--questions', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--index', type=Path, help='saved corpus index: built and saved if missing, else loaded')
    ap.add_argument('--index-only', action='store_true', help='build and save the index, then exit')
    ap.add_argument('--shard', default='0/1', help='i/n: process every n-th question starting at i')
    ap.add_argument('--threads', type=int, default=0)
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''   # the answer model owns the GPU; see memory note on driver faults
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    import sqlite3
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(args.package.resolve()))
    mod = importlib.import_module('main')
    from reranker import rerank_texts
    corpus_dir = str(args.corpus.resolve())
    if args.index and args.index.exists():
        # Workers share one corpus index built once, instead of each parsing and embedding every document.
        knowledge = mod.PaperDB(mod.DEFAULT_DB_PATH, in_memory=True, device=mod.DEVICE)
        corpus = mod.PaperDB(args.index, in_memory=True, device=mod.DEVICE)
        corpus._model = knowledge.model
        mod._drop_duplicates(knowledge, corpus)
        toolbox = mod.Toolbox([corpus, knowledge])
        toolbox.fuzzy_acronyms = mod.FUZZY_ACRONYMS
        mod._cache[('retrievers', corpus_dir)] = (corpus, knowledge)
        mod._cache[('toolbox', corpus_dir)] = toolbox
    else:
        corpus, knowledge = mod._retrievers(corpus_dir)
        toolbox = mod._cache[('toolbox', corpus_dir)]
        if args.index:
            args.index.parent.mkdir(parents=True, exist_ok=True)
            with sqlite3.connect(args.index) as target:
                corpus.conn.backup(target)
            print(f'saved corpus index {args.index}', flush=True)
    if args.index_only:
        return
    dbs = dict(corpus=corpus, library=knowledge)
    args.out.mkdir(parents=True, exist_ok=True)
    questions = json.loads(args.questions.read_text(encoding='utf-8'))
    shard, shards = (int(x) for x in args.shard.split('/'))
    questions = questions[shard::shards]
    started = time.monotonic()
    for n, q in enumerate(questions, 1):
        target = args.out / f"{q['id']}.json.gz"
        if target.exists():
            continue
        question = q['question']
        views = dict(q=question)
        expanded = toolbox.expand_query(question)
        if expanded.strip() and expanded.casefold() != question.casefold():
            views['exp'] = expanded
        for i, view in enumerate(mod._intent_queries(question)):
            views[f'intent{i}'] = view
        passages, lists = {}, {}

        def record(db_name, hits):
            keys = []
            for hit in hits:
                k = key(db_name, hit)
                if k not in passages:
                    passages[k] = dict(db=db_name, text=hit['text'], title=hit.get('title') or '', source=hit.get('source') or '',
                                       paper_id=hit.get('paper_id'), position=hit.get('position'), kind=hit.get('kind'),
                                       dense=float(hit.get('score') or 0.0), table=hit['text'].startswith('Table '))
                keys.append(k)
            return keys

        boost = mod.qtype_boost(question)
        for name, view in views.items():
            lists[f'corpus:{name}'] = record('corpus', corpus.search(view, k=CORPUS_K, max_per_paper=mod.MAX_CONTEXT_PAPERS, boost_any=boost))
            lists[f'library:{name}'] = record('library', knowledge.search(view, k=LIBRARY_K, max_per_paper=4))
        lists['tables'] = record('corpus', corpus.search(question, k=TABLE_K, max_per_paper=3, all_of=('has:table',)))
        named = sorted(mod._matched_sources(question, corpus, knowledge))
        if named:
            queries = list(views.values())[:2]
            lists['named:corpus'] = record('corpus', mod._identity_restricted_hits(question, corpus, queries, 60, set(named)))
            lists['named:library'] = record('library', mod._identity_restricted_hits(question, knowledge, queries, 60, set(named)))
        keys = list(passages)
        scores = rerank_texts(question, [f"{passages[k]['title']}. {passages[k]['text']}" for k in keys], device='cpu')
        for k, s in zip(keys, scores):
            passages[k]['rerank'] = float(s)
            passages[k]['tokens'] = len(tokenizer(passages[k]['text'], add_special_tokens=False)['input_ids'])
        neighbors = {}
        top = sorted((k for k in keys if passages[k]['kind'] == 'text'), key=lambda k: -passages[k]['rerank'])[:NEIGHBOR_TOP]
        for k in top:
            p = passages[k]
            hit = dict(id=int(k.split(':')[1]), paper_id=p['paper_id'], position=p['position'])
            out = []
            for nb in mod._neighbor_hits(hit, dbs[p['db']], NEIGHBOR_DEPTH):
                follows = (nb.get('position') or 0) > (p['position'] or 0)
                text = mod._trim_overlap(nb['text'], p['text'], follows)
                out.append(dict(key=key(p['db'], nb), text=text, position=nb.get('position'),
                                tokens=len(tokenizer(text, add_special_tokens=False)['input_ids'])))
            neighbors[k] = out
        record_out = dict(q, views=views, named=named, lists=lists, passages=passages, neighbors=neighbors)
        with gzip.open(target, 'wt', encoding='utf-8') as handle:
            json.dump(record_out, handle)
        if n % 10 == 0 or n == len(questions):
            print(f'{n}/{len(questions)} questions, {len(passages)} passages last, {time.monotonic()-started:.0f}s', flush=True)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
