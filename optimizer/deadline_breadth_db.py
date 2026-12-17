"""Does shipping the 3,004-paper library change V62's contexts, and for which benchmarks?

One CPU process indexes the sample corpus once, then swaps only the bundled
database (ARXIV_K stays 0, so the library is consulted for named papers and
acronym expansion). Reports named-paper matches for every pool question and
context changes for the public samples plus a fixed slice of the other families.
"""
import importlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_breadth_v63_20261013'
PACKAGE = ROOT / 'dist/submission_v63_breadth_candidate'
DATABASES = dict(v62=ROOT / 'dist/submission_v62_named_candidate/papers.db', v63=PACKAGE / 'papers.db')
EVERY = 4  # non-sample pool questions: every fourth, in pool order


def family(qid):
    return re.sub(r'[-_][0-9a-f_]+$', '', qid)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(PACKAGE))
    mod = importlib.import_module('main')
    assert mod.ARXIV_K == 0 and mod.IDENTITY_MATCH
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    pool = json.loads((ROOT / 'results/v60/pool.json').read_text(encoding='utf-8'))
    others = [i for i in pool if not i['id'].startswith('sample_')]
    chosen = [i for i in pool if i['id'].startswith('sample_')] + others[::EVERY]
    started = time.monotonic()
    corpus = None
    records = {i['id']: dict(id=i['id'], family=family(i['id']), question=i['question'], reference=i['reference'],
                             named={}, contexts={}) for i in pool}
    for name, path in DATABASES.items():
        knowledge = mod.PaperDB(path, in_memory=True, device=mod.DEVICE)
        if corpus is None:
            corpus = mod._index_corpus(corpus_dir, knowledge.model)
        dropped = mod._drop_duplicates(knowledge, corpus)
        toolbox = mod.Toolbox([corpus, knowledge])
        toolbox.fuzzy_acronyms = mod.FUZZY_ACRONYMS
        mod._cache[('retrievers', corpus_dir)] = (corpus, knowledge)
        mod._cache[('toolbox', corpus_dir)] = toolbox
        mod._CONTEXT_SELECTION_CACHE.clear()
        print(f'{name}: {knowledge.stats()} after dropping {dropped} duplicates, {time.monotonic()-started:.0f}s', flush=True)
        for item in pool:
            records[item['id']]['named'][name] = sorted(mod._matched_sources(item['question'], corpus, knowledge))
        for n, item in enumerate(chosen, 1):
            records[item['id']]['contexts'][name] = mod._build_context(item['question'], corpus_dir, tokenizer)
            if n % 10 == 0:
                print(f'{name}: {n}/{len(chosen)} contexts, {time.monotonic()-started:.0f}s', flush=True)
        (OUT / 'contexts.json').write_text(json.dumps(list(records.values()), indent=1), encoding='utf-8')
    summary = {}
    for record in records.values():
        row = summary.setdefault(record['family'], dict(questions=0, named_v62=0, named_v63=0, contexts=0, changed=[]))
        row['questions'] += 1
        row['named_v62'] += bool(record['named']['v62'])
        row['named_v63'] += bool(record['named']['v63'])
        if record['contexts']:
            row['contexts'] += 1
            if record['contexts']['v62'] != record['contexts']['v63']:
                row['changed'].append(record['id'])
    (OUT / 'report.json').write_text(json.dumps(dict(summary=summary, seconds=time.monotonic()-started,
        limitation='Context and matcher comparison only; no answers were generated.'), indent=1), encoding='utf-8')
    print(json.dumps(summary, indent=1), flush=True)
    print(f'FINISHED in {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
