"""Public-question contexts from a package at a smaller evidence budget (CPU only)."""
import argparse, importlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--package', type=Path, required=True)
    ap.add_argument('--budget', type=int, required=True)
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
    mod.RETRIEVAL_CONTEXT_TOKENS = args.budget
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    rows = json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8'))
    records, started = [], time.monotonic()
    for row in rows:
        context = mod._build_context(row['question'], corpus_dir, tokenizer)
        records.append(dict(id=f"sample_{row['id']:02d}", question=row['question'], reference=row['answer'],
                            domain=row['domain'], contexts=dict(candidate=context),
                            context_tokens=len(tokenizer(context, add_special_tokens=False)['input_ids'])))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(records, indent=1), encoding='utf-8')
    print(f'FINISHED {len(records)} contexts, mean {sum(r["context_tokens"] for r in records)/len(records):.0f} tokens, '
          f'{time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
