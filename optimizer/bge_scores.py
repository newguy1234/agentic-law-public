"""Score feature-store candidates with a BGE cross-encoder reranker (FlagEmbedding), CPU, in the tools environment.

For each selected question, the candidates scored are the union of the top 80 by the existing MiniLM cross-encoder
and the top 80 by first-stage fusion, so the comparison covers what either ranking would put in the context.
Scores are written to results/hh/bge_scores.json for hh comparison in the main environment.

    .venv-tools\\Scripts\\python.exe optimizer/bge_scores.py --model BAAI/bge-reranker-base --families sample syn_dones qasa accel_ir
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--model', default='BAAI/bge-reranker-base')
    ap.add_argument('--families', nargs='+', default=['sample', 'syn_dones', 'qasa', 'accel_ir'])
    ap.add_argument('--out', default=str(ROOT / 'results/hh/bge_scores.json'))
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    from FlagEmbedding import FlagReranker
    reranker = FlagReranker(args.model, use_fp16=False, devices=['cpu'])
    out = json.loads(Path(args.out).read_text(encoding='utf-8')) if Path(args.out).exists() else {}
    started, pairs = time.monotonic(), 0
    for store in (ROOT / 'results/hh/features', ROOT / 'results/hh/features_accel'):
        for path in sorted(store.glob('*.json.gz')):
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                r = json.load(handle)
            if r['family'] not in args.families or r['id'] in out:
                continue
            p = r['passages']
            fusion = {}
            for name, keys in r['lists'].items():
                for rank, k in enumerate(keys[:120], 1):
                    fusion[k] = fusion.get(k, 0.0) + 1 / (60 + rank)
            keys = list(dict.fromkeys(sorted(p, key=lambda k: -p[k]['rerank'])[:80] + sorted(fusion, key=lambda k: -fusion[k])[:80]))
            scores = reranker.compute_score([[r['question'], f"{p[k]['title']}. {p[k]['text'][:1500]}"] for k in keys], batch_size=32)
            out[r['id']] = dict(zip(keys, (float(s) for s in scores)))
            pairs += len(keys)
            if len(out) % 10 == 0:
                Path(args.out).write_text(json.dumps(out), encoding='utf-8')
                print(f'{len(out)} questions, {pairs} pairs, {time.monotonic()-started:.0f}s', flush=True)
    Path(args.out).write_text(json.dumps(out), encoding='utf-8')
    print(f'FINISHED {len(out)} questions, {pairs} pairs, {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
