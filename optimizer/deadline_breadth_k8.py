"""Context-level look at open library retrieval (ARXIV_K=8) on top of the V63 package. No answers."""
import importlib, json, os, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/submission_breadth_v63_20261013'
PACKAGE = ROOT / 'dist/submission_v63_breadth_candidate'


def main():
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    sys.dont_write_bytecode = True
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct', local_files_only=True)
    sys.path.insert(0, str(PACKAGE))
    mod = importlib.import_module('main')
    mod.ARXIV_K = 8
    corpus_dir = str(ROOT / 'data/sample_corpus/pdfs')
    records = json.loads((OUT / 'contexts.json').read_text(encoding='utf-8'))
    started = time.monotonic()
    done = 0
    for record in records:
        if record['contexts']:
            record['contexts']['v63_k8'] = mod._build_context(record['question'], corpus_dir, tokenizer)
            done += 1
            if done % 10 == 0:
                print(f'{done} contexts, {time.monotonic()-started:.0f}s', flush=True)
    (OUT / 'contexts_k8.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
    print(f'FINISHED in {time.monotonic()-started:.0f}s', flush=True)


if __name__ == '__main__':
    main()
