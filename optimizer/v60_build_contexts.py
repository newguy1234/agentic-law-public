"""Build competition-style evaluation contexts with a real submission package's retrieval.

Runs the package's own `_build_context` over the reconstructed noisy sample corpus (supplied sources plus
distractors) for the 25 public samples and the synthetic DONES/AI questions, and stores one context per
question under results/v60/contexts/<id>.json, keyed by variant. No reference text reaches retrieval.

    python optimizer/v60_build_contexts.py --package dist/submission_lean_v57_consolidated --variant v57
    python optimizer/v60_build_contexts.py --package submission_v60 --variant kb --arxiv-k 8 --identity
"""
import argparse
import importlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v60/contexts'
CORPUS = ROOT / 'data/sample_corpus/pdfs'
TOKENIZER_REPO = 'allenai/Olmo-3.1-32B-Instruct'


def questions():
    rows = []
    for q in json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8')):
        rows.append(dict(id=f"sample_{q['id']:02d}", domain='DONES' if q['domain'] == 'DONES' else 'AI',
                         family='comp', group=f"sample:{q['id']}", question=q['question'], reference=q['answer']))
    for name, domain in (('synthetic-v2-ai', 'AI'), ('synthetic-v2-dones', 'DONES'), ('synthetic-ifmif-dones', 'DONES')):
        for line in (ROOT / f'data/qa/{name}.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                q = json.loads(line)
                rows.append(dict(id=q['id'], domain=domain, family='comp', group='syn:' + (q.get('paper') or q['id']),
                                 question=q['question'], reference=q['answer']))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--variant', required=True)
    ap.add_argument('--arxiv-k', type=int, default=0)
    ap.add_argument('--identity', action='store_true')
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()
    from huggingface_hub import snapshot_download
    tok_dir = snapshot_download(TOKENIZER_REPO, allow_patterns=['tokenizer*', 'special_tokens_map.json', 'config.json',
                                                                 'generation_config.json', 'chat_template*'])
    os.environ['HF_HUB_OFFLINE'] = '1'
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(tok_dir)
    package = (ROOT / args.package).resolve()
    sys.path.insert(0, str(package))
    os.chdir(package)
    main_module = importlib.import_module('main')
    main_module.ARXIV_K = args.arxiv_k
    main_module.IDENTITY_MATCH = args.identity
    print(json.dumps(dict(package=str(package), variant=args.variant, arxiv_k=main_module.ARXIV_K,
                          identity=main_module.IDENTITY_MATCH, rerank=main_module.RERANK,
                          cap=main_module.MAX_CONTEXT_PAPERS, order=main_module.CONTEXT_ORDER)), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    rows = questions()[:args.limit or None]
    for n, q in enumerate(rows, 1):
        target = OUT / f"{q['id']}.json"
        record = json.loads(target.read_text(encoding='utf-8')) if target.exists() else dict(q, contexts={})
        if args.variant in record['contexts']:
            continue
        started = time.time()
        context = main_module._build_context(q['question'], str(CORPUS), tokenizer)
        record['contexts'][args.variant] = context
        record.setdefault('context_tokens', {})[args.variant] = len(tokenizer(context, add_special_tokens=False)['input_ids'])
        target.write_text(json.dumps(record, indent=1, ensure_ascii=False), encoding='utf-8')
        print(f"{n}/{len(rows)} {q['id']} {record['context_tokens'][args.variant]} tok {time.time() - started:.1f}s",
              flush=True)


if __name__ == '__main__':
    main()
