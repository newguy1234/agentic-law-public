"""Exercise packaged PDF parsing, embedding, retrieval, reranking and formatting offline on CPU."""
import argparse
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    root = Path(__file__).resolve().parents[1]
    package, out = args.package.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    corpus = out / 'smoke_corpus'
    corpus.mkdir(exist_ok=True)
    pdf = next((root / 'data/sample_corpus/pdfs/clean').glob('A_Simple_Framework_for_Contrastive_Learning*.pdf'))
    shutil.copy2(pdf, corpus / pdf.name)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import torch
    torch.set_num_threads(2)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(package))
    mod = importlib.import_module('main')
    assert Path(mod.__file__).parent == package
    mod.DEVICE = 'cpu'
    assert mod.DEVICE == 'cpu'
    started = time.monotonic()
    question = 'In SimCLR, what is the role of the nonlinear projection head in contrastive learning?'
    context = mod._build_context(question, str(corpus), tokenizer)
    supplied, knowledge = mod._retrievers(str(corpus))
    assert context.strip(), 'Empty context'
    assert 'projection' in context.casefold(), 'Requested concept missing from retrieved context'
    assert supplied.stats()['papers'] == 1
    assert mod.RERANK, 'Packaged reranker disabled'
    # Same-process repeat checks cached retrieval and stable formatting.
    assert mod._build_context(question, str(corpus), tokenizer) == context
    (out / 'smoke_context.txt').write_text(context, encoding='utf-8')
    report = dict(passed=True, package=str(package), device=mod.DEVICE,
                  seconds=time.monotonic()-started, context_tokens=len(tokenizer.encode(context)),
                  corpus=supplied.stats(), knowledge=knowledge.stats(), rerank=mod.RERANK,
                  limitation='One real PDF; retrieval only. Answer LLM and competition environment not exercised.')
    (out / 'retrieval_smoke.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
