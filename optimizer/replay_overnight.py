"""Replay frozen overnight contexts on Ollama without retrieval dependencies.

No reference answers or gold paper IDs are sent to the model. Results are a
development diagnostic, not an independent accuracy or competition estimate.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'results/overnight_v58_20261012'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def request(url, endpoint, body=None):
    req = urllib.request.Request(url.rstrip('/') + endpoint,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=1800) as response:
        value = json.load(response)
    if value.get('error'):
        raise RuntimeError(value['error'])
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default='olmo-3.1:32b-instruct')
    parser.add_argument('--url', default='http://127.0.0.1:11434')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--prompt', choices=['baseline', 'grounding'], default='baseline')
    parser.add_argument('--num-batch', type=int, default=256)
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    if args.out is None:
        suffix = '' if args.prompt == 'baseline' else '_grounding'
        args.out = ROOT / ('results/olmo32b_overnight_replay_20261013' + suffix)
    if not 1 <= args.limit <= 8 or args.num_batch < 1:
        parser.error('limit must be 1..8 and num-batch must be positive')
    source = read(BASE / 'answers/manifest.json')
    records = [read(BASE / 'contexts_r2' / (qid + '.json')) for qid in source['questions'][:args.limit]]
    prompts = [record['variants']['v57']['prompt'] for record in records]
    if args.prompt == 'grounding':
        instruction = (BASE / 'grounding_prompt_candidate.txt').read_text(encoding='utf-8').strip()
        replaced = []
        for prompt in prompts:
            if not prompt.startswith('<|im_start|>system\n'):
                raise RuntimeError('Unexpected saved chat template')
            _, remainder = prompt.split('<|im_end|>', 1)
            replaced.append('<|im_start|>system\n' + instruction + '<|im_end|>' + remainder)
        prompts = replaced
    for record in records:
        if record['variants']['v57']['prompt_tokens'] + 2048 + (1024 if args.prompt == 'grounding' else 0) > 16384:
            raise RuntimeError('Saved prompt exceeds context budget')
    print(json.dumps({'questions': len(records), 'saved_baseline_prompt_tokens': [r['variants']['v57']['prompt_tokens'] for r in records],
                      'model': args.model, 'out': str(args.out)}), flush=True)
    if args.preflight:
        return
    models = request(args.url, '/api/tags')['models']
    model = next((m for m in models if m['name'] == args.model), None)
    if model is None:
        raise RuntimeError('Requested model is not installed')
    options = dict(temperature=0, seed=83, num_ctx=16384, num_batch=args.num_batch, num_predict=2048)
    manifest = dict(model=args.model, digest=model['digest'], options=options,
                    questions=source['questions'][:args.limit],
                    prompt_hashes=[hashlib.sha256(p.encode()).hexdigest() for p in prompts],
                    note='Frozen V57 prompts; historical 7B comparison changes model and hardware. Development diagnostic only.')
    if args.prompt == 'grounding':
        manifest['note'] = 'Existing grounding candidate changes only system instruction versus 32B baseline. Same development questions; not an independent holdout.'
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / 'manifest.json'
    if manifest_path.exists() and read(manifest_path) != manifest:
        raise RuntimeError('Run configuration changed; choose a separate output directory')
    lock = args.out / 'run.lock'
    with lock.open('x', encoding='utf-8') as handle:
        handle.write(str(time.time()))
    try:
        save(manifest_path, manifest)
        target = args.out / 'answers.json'
        answers = read(target) if target.exists() else []
        for record, prompt in zip(records, prompts):
            q = record['question']
            if any(a['id'] == q['id'] for a in answers):
                continue
            save(args.out / 'status.json', dict(phase='generating', question=q['id'], completed=len(answers)))
            started = time.monotonic()
            result = request(args.url, '/api/generate', dict(model=args.model, prompt=prompt,
                raw=True, stream=False, keep_alive='10m', options=options))
            if not result.get('done') or not result.get('response', '').strip():
                raise RuntimeError('Incomplete or empty model response')
            item = dict(id=q['id'], domain=q['domain'], answer=result['response'], seconds=time.monotonic()-started,
                        **{k: result.get(k) for k in ('done_reason', 'prompt_eval_count', 'eval_count',
                           'load_duration', 'prompt_eval_duration', 'eval_duration')})
            item['truncated'] = result.get('done_reason') == 'length'
            answers.append(item)
            save(target, answers)
            save(args.out / 'runtime.json', request(args.url, '/api/ps'))
            print(json.dumps({k: v for k, v in item.items() if k != 'answer'}), flush=True)
        save(args.out / 'status.json', dict(phase='complete_ungraded', completed=len(answers),
             truncated=sum(a['truncated'] for a in answers), seconds=sum(a['seconds'] for a in answers)))
    except Exception as exc:
        save(args.out / 'status.json', dict(phase='failed', error=repr(exc)))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
