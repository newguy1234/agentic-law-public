"""Reranker evidence signals for a library gate: best supplied-corpus passage against best library passage."""
import importlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_breadth_v63_20261013'
PACKAGE = ROOT / 'dist/submission_v64_breadth_open_candidate'


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(PACKAGE))
    mod = importlib.import_module('main')
    assert mod.ARXIV_K == 8
    seen = {}
    original = mod.rerank

    def traced(question, hits, *args, **kwargs):
        ranked = original(question, hits, *args, **kwargs)
        seen['ranked'] = [(str(h.get('source', '')).startswith('corpus:'), h.get('rerank_score')) for h in ranked]
        return ranked

    mod.rerank = traced
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    records = json.loads((OUT / 'contexts_k8.json').read_text(encoding='utf-8'))
    rows = []
    started = time.monotonic()
    for record in records:
        if not record['contexts']:
            continue
        seen.clear()
        context = mod._build_context(record['question'], corpus_dir, tokenizer)
        ranked = seen.get('ranked', [])
        corpus = [s for c, s in ranked if c]
        library = [s for c, s in ranked if not c]
        rows.append(dict(id=record['id'], family=record['family'], same_as_cached=context == record['contexts']['v63_k8'],
                         corpus_best=max(corpus, default=None), library_best=max(library, default=None),
                         library_in_top10=sum(not c for c, _ in ranked[:10]), named=bool(record['named']['v63'])))
        (OUT / 'gate_signals.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
    print(f'FINISHED {len(rows)} in {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
