"""Contexts with per-node retrieval: one search per requirement-graph node, best passage per node reserved first.

For questions whose guided requirement graph has two or more value/entity/rule nodes, each node's description is
searched in the corpus (top 20), the hits are reranked against "question + node", and the best passage per node is
placed at the front of the context; the package's normal selection fills the rest of the same token budget.
Other questions keep the package's context unchanged. CPU only.

    python optimizer/dev_contexts_nodes.py --package dist/submission_v66_titles_candidate --corpus <dir> \
        --questions <dev.json> --requirements results/requirements_llm_v3/feature_questions.json --out <contexts.json>
"""
import argparse
import importlib
import json
import os
from pathlib import Path
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--questions', type=Path, required=True)
    ap.add_argument('--requirements', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(args.package.resolve()))
    mod = importlib.import_module('main')
    from reranker import rerank_texts
    graphs = {r['id']: (r.get('llm') or {}).get('graph') or [] for r in json.loads(args.requirements.read_text(encoding='utf-8'))}
    rows = json.loads(args.questions.read_text(encoding='utf-8'))
    corpus_dir = str(args.corpus.resolve())
    budget = min(mod.MAX_CONTEXT_TOKENS, mod.RETRIEVAL_CONTEXT_TOKENS)
    records, started, used_nodes = [], time.monotonic(), 0
    for n, row in enumerate(rows, 1):
        corpus, knowledge = mod._retrievers(corpus_dir)
        toolbox = mod._cache[('toolbox', corpus_dir)]
        selected = mod._select_context_hits(row['question'], corpus_dir, tokenizer, corpus, knowledge, toolbox)
        nodes = [g for g in graphs.get(row['id'], []) if g.get('kind') in ('value', 'entity', 'rule') and g.get('what')]
        reserved = []
        if len(nodes) >= 2:
            seen = {(h.get('source', ''), int(h['id'])) for h in reserved}
            for node in nodes[:4]:
                hits = corpus.search(f"{node['what']}", k=20, max_per_paper=mod.MAX_CONTEXT_PAPERS)
                if not hits:
                    continue
                scores = rerank_texts(f"{row['question']} {node['what']}", [f"{h.get('title', '')}. {h['text']}" for h in hits], device='cpu')
                best = hits[max(range(len(hits)), key=lambda i: scores[i])]
                key = (best.get('source', ''), int(best['id']))
                if key not in seen:
                    reserved.append(best)
                    seen.add(key)
            used_nodes += bool(reserved)
        final, used, keys = [], 0, set()
        for hit in reserved + list(selected):
            key = (hit.get('source', ''), int(hit['id']))
            if key in keys or not hit['text'].strip():
                continue
            cost = len(tokenizer(hit['text'], add_special_tokens=False)['input_ids'])
            if cost > budget - used:
                continue
            final.append(hit)
            keys.add(key)
            used += cost
        context = mod.format_hits(final, max_chars=10_000, label=toolbox.label)
        records.append(dict(row, contexts=dict(candidate=context), reserved_nodes=len(reserved)))
        if n % 10 == 0 or n == len(rows):
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(records, indent=1), encoding='utf-8')
            print(f'{n}/{len(rows)} contexts, {used_nodes} with reserved node passages, {time.monotonic()-started:.0f}s', flush=True)
    print('FINISHED', flush=True)


if __name__ == '__main__':
    main()
