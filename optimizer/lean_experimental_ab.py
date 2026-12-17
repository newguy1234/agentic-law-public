"""Resumable 2x2 prompt/layout experiment; never alters the submission artifact."""
import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from lean_prompt_ab import ROOT, QASA, load_qasa, save, ollama_shim


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--model', default='olmo-3:7b-instruct')
    ap.add_argument('--out', type=Path, default=ROOT / 'results/lean_experimental_factorial')
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    previous = json.loads((ROOT / 'results/lean_prompt_ab_remote25/questions.json').read_text(encoding='utf-8'))
    excluded = {q['id'] for q in previous}
    questions = [q for q in load_qasa(200, args.seed) if q['id'] not in excluded][:args.n]
    if len(questions) != args.n:
        raise RuntimeError('Not enough questions outside the prior prompt comparison.')
    configs = [('baseline', 'passages', 'submission/system_prompt.txt'),
               ('outline_only', 'evidence_source', 'submission/system_prompt.txt'),
               ('prompt_only', 'passages', 'prompts/v54_lean_constructive.txt'),
               ('combined', 'evidence_source', 'prompts/v54_lean_constructive.txt')]
    prompts = {name: (ROOT / prompt).read_text(encoding='utf-8').strip() for name, _, prompt in configs}
    config = {'model': args.model, 'n': args.n, 'seed': args.seed, 'max_tokens': 2048,
              'excluded_previous_questions': len(excluded), 'source_order': True,
              'passage_cap': 10, 'prompts': prompts, 'variants': configs,
              'code_hashes': {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
                              for p in ['submission/main.py', 'submission/evidence_context.py']}}
    manifest = args.out / 'config.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != json.loads(json.dumps(config)):
        raise RuntimeError('Experiment configuration changed. Use a new output directory.')
    save(manifest, config)
    save(args.out / 'questions.json', questions)

    sys.path.insert(0, str(ROOT / 'submission'))
    import main as submission
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct', local_files_only=True)
    submission.ARXIV_K = 0
    submission.CONTEXT_ORDER = 'source'
    submission.MAX_CONTEXT_PAPERS = 10
    original_read = submission._read_file
    progress = [0]

    def read_with_progress(path):
        result = original_read(path)
        progress[0] += 1
        if progress[0] % 10 == 0:
            print(f'Indexing: {progress[0]} documents parsed', flush=True)
        return result

    submission._read_file = read_with_progress
    contexts = {}
    for q in questions:
        path = args.out / (q['id'].replace('#', '_') + '_contexts.json')
        if path.exists():
            contexts[q['id']] = json.loads(path.read_text(encoding='utf-8'))
            continue
        pair = {}
        for layout in ['passages', 'evidence_source']:
            submission.CONTEXT_LAYOUT = layout
            pair[layout] = submission._build_context(q['question'], str(QASA / 'pdfs'), tokenizer)
        # Both layouts use the same cached relevance-selected evidence set.
        pair['token_counts'] = {k: len(tokenizer(v, add_special_tokens=False)['input_ids'])
                               for k, v in pair.items()}
        save(path, pair)
        contexts[q['id']] = pair
        print(f"Contexts saved: {q['id']} {pair['token_counts']}", flush=True)
    submission._cache.clear()
    import reranker
    reranker._model = None
    gc.collect()
    ollama_shim.install(args.model)
    tokenizer, model = submission._load('allenai/Olmo-3-7B-Instruct')
    for index, q in enumerate(questions):
        # Rotate execution order so one condition is not always first/last.
        order = configs[index % len(configs):] + configs[:index % len(configs)]
        for name, layout, _ in order:
            path = args.out / f'answers_{name}.json'
            payload = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {'package': name, 'results': []}
            if any(row['id'] == q['id'] for row in payload['results']):
                continue
            print(f"Generating {index + 1}/{len(questions)} {name}: {q['id']}", flush=True)
            before = dict(ollama_shim.STATS)
            started = time.time()
            messages = [{'role': 'system', 'content': prompts[name]},
                        {'role': 'user', 'content': submission._lean_user(q['question'], contexts[q['id']][layout])}]
            answer = submission._generate_plain(tokenizer, model, messages, 2048)
            stats = {k: ollama_shim.STATS[k] - before[k] for k in before}
            if not answer.strip() or stats['calls'] != 1:
                raise RuntimeError('Invalid generation: refusing to score an empty answer or fallback.')
            payload['results'].append({'id': q['id'], 'domain': 'QASA', 'question_type': q['question_type'],
                                       'answer': answer, 'seconds': time.time() - started, 'llm': stats})
            payload['results'].sort(key=lambda r: [x['id'] for x in questions].index(r['id']))
            payload['total_seconds'] = sum(r['seconds'] for r in payload['results'])
            save(path, payload)
            print(f"Saved {name}: {stats['generated_tokens']} tokens, {stats['seconds']:.0f}s", flush=True)
    env = dict(os.environ, E2E_JUDGE_OLLAMA_URL='http://localhost:11434', E2E_JUDGE_WORKERS='1')
    subprocess.run([sys.executable, str(ROOT / 'kaggle/e2e_judge.py'),
                    str(args.out / 'questions.json'), str(args.out), args.model, '--calibrate'],
                   env=env, check=True)


if __name__ == '__main__':
    main()
