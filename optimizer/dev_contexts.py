"""Contexts for a dev question file from a package's own retrieval, on CPU.

    python optimizer/dev_contexts.py --package dist/<pkg> --corpus data/eval_corpus/public_complete \
        --questions results/evaluator_v2_20261014/dev.json --out <dir>/contexts.json [--set NAME=VALUE ...]
"""
import argparse, ast, importlib, json, os, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--corpus', type=Path, required=True)
    ap.add_argument('--questions', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--set', action='append', default=[], metavar='NAME=VALUE')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # the answer model owns the GPU
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(args.package.resolve()))
    mod = importlib.import_module('main')
    for assignment in args.set:
        name, value = assignment.split('=', 1)
        assert hasattr(mod, name), name
        setattr(mod, name, ast.literal_eval(value))
    rows = json.loads(args.questions.read_text(encoding='utf-8'))
    corpus_dir = str(args.corpus.resolve())
    records, started = [], time.monotonic()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for n, row in enumerate(rows, 1):
        context = mod._build_context(row['question'], corpus_dir, tokenizer)
        records.append(dict(row, contexts=dict(candidate=context),
                            context_tokens=len(tokenizer(context, add_special_tokens=False)['input_ids'])))
        if n % 10 == 0 or n == len(rows):
            args.out.write_text(json.dumps(records, indent=1), encoding='utf-8')
            print(f'{n}/{len(rows)} contexts, {time.monotonic()-started:.0f}s', flush=True)
    print(f'FINISHED {len(records)} contexts, mean {sum(r["context_tokens"] for r in records)/len(records):.0f} tokens', flush=True)


if __name__ == '__main__':
    main()
