"""Predeclared 32B answer ablations on saved development contexts (no retrieval rebuild)."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from replay_overnight import BASE, ROOT, read, request, save

OUT = ROOT / 'results/science_campaign_20261013'
MODEL = 'olmo-3.1:32b-instruct'
RUNTIME_PATH = ROOT / 'results/olmo32b_speed_20261013/runtime_selected.json'
URL = read(RUNTIME_PATH)['url'] if RUNTIME_PATH.exists() else 'http://127.0.0.1:11434'
CONCISE = ('\n\nGive only the information needed to resolve the question. Prefer one to four sentences, '
           'unless the question requires a longer list, derivation, or calculation. Stop once all requested '
           'parts are answered. Do not append a survey of related work or a separate sources list. '
           'Do not introduce extra claims merely because they concern a related topic.')


def prepare():
    old_ids = read(BASE / 'answers/manifest.json')['questions']
    records = [read(p) for p in sorted((BASE / 'contexts_r2').glob('*.json'))
               if p.stem not in ('manifest', 'summary', 'status')]
    excluded_papers = {r['question']['paper'] for r in records if r['question']['id'] in old_ids}
    rng = random.Random(20261013)
    selected = []
    for domain in ('AI-QASA', 'Physics-AccelIR'):
        pool = [r for r in records if r['question']['domain'] == domain and r['question']['paper'] not in excluded_papers]
        rng.shuffle(pool)
        papers = set()
        chosen = []
        for record in pool:
            paper = record['question']['paper']
            if paper not in papers:
                chosen.append(record)
                papers.add(paper)
            if len(chosen) == 8:
                break
        if len(chosen) != 8:
            raise RuntimeError('Insufficient source groups')
        for i, record in enumerate(chosen):
            selected.append(dict(id=record['question']['id'], domain=domain, paper=record['question']['paper'],
                                 split='screen' if i < 4 else 'validation',
                                 context_sha256=hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()))
    speed = read(RUNTIME_PATH)
    # All 80 baseline prompts <= 10,134 tokens; 2,048 output plus concise instruction fits 12,288.
    options = dict(temperature=0, seed=83, num_ctx=max(12288, speed['num_ctx']),
                   num_batch=speed['num_batch'], num_predict=2048)
    return dict(model=MODEL, options=options, url=speed['url'], parallel=speed['parallel'], cache_type=speed['cache_type'], questions=selected, variants=['baseline','concise','compact6k'],
                concise_instruction=CONCISE,
                note='16 development questions, source groups disjoint from earlier 8 and between splits. '
                     'All contexts predate this campaign and were previously inspected for retrieval. '
                     'No pristine competition holdout. No gold source identity is sent to generation.')


def prompt_for(record, variant):
    prompt = record['variants']['compact6k' if variant == 'compact6k' else 'v57']['prompt']
    if variant == 'concise':
        system, remainder = prompt.split('<|im_end|>', 1)
        prompt = system + CONCISE + '<|im_end|>' + remainder
    return prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = prepare()
    if (OUT / 'manifest.json').exists() and read(OUT / 'manifest.json') != manifest:
        raise RuntimeError('Manifest changed; preserve earlier experiment')
    save(OUT / 'manifest.json', manifest)
    if args.prepare_only:
        print(json.dumps(manifest, indent=2))
        return
    installed = next(m for m in request(URL, '/api/tags')['models'] if m['name'] == MODEL)
    identity = dict(model=MODEL, digest=installed['digest'])
    if (OUT / 'model.json').exists() and read(OUT / 'model.json') != identity:
        raise RuntimeError('Model digest changed')
    save(OUT / 'model.json', identity)
    lock = OUT / 'run.lock'
    with lock.open('x') as handle:
        handle.write(str(time.time()))
    try:
        results = read(OUT / 'answers.json') if (OUT / 'answers.json').exists() else []
        jobs=[]
        for split in ('screen', 'validation'):
            for i, q in enumerate(q for q in manifest['questions'] if q['split'] == split):
                record = read(BASE / 'contexts_r2' / (q['id'] + '.json'))
                variants = manifest['variants'][i % 3:] + manifest['variants'][:i % 3]
                for variant in variants:
                    if any(r['id'] == q['id'] and r['variant'] == variant for r in results):
                        continue
                    jobs.append((q,record,variant))
        def generate(job):
            q,record,variant=job
            started = time.monotonic()
            prompt = prompt_for(record, variant)
            result = request(URL, '/api/generate', dict(model=MODEL, prompt=prompt, raw=True, stream=False,
                             keep_alive='30m', options=manifest['options']))
            if not result.get('done') or not result.get('response', '').strip():
                raise RuntimeError('Empty or incomplete answer')
            row = dict(id=q['id'], domain=q['domain'], split=q['split'], variant=variant, answer=result['response'],
                seconds=time.monotonic()-started, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                truncated=result.get('done_reason') == 'length',
                **{k:result.get(k) for k in ('done_reason','prompt_eval_count','eval_count','prompt_eval_duration','eval_duration')})
            if row['prompt_eval_count'] + row['eval_count'] >= manifest['options']['num_ctx']:
                raise RuntimeError('Context budget exhausted')
            return row
        campaign_started=time.monotonic()
        with ThreadPoolExecutor(max_workers=manifest['parallel']) as pool:
            for offset in range(0,len(jobs),manifest['parallel']):
                batch=jobs[offset:offset+manifest['parallel']]
                save(OUT / 'status.json',dict(phase='generating',completed=len(results),total=48,
                     active=[dict(id=q['id'],variant=v,split=q['split']) for q,_,v in batch]))
                errors=[]
                for future in as_completed([pool.submit(generate,job) for job in batch]):
                    try:
                        row=future.result()
                    except Exception as exc:
                        errors.append(exc)
                        continue
                    results.append(row)
                    save(OUT / 'answers.json',results)
                    print(json.dumps({k:v for k,v in row.items() if k!='answer'}),flush=True)
                if errors:
                    raise errors[0]
        save(OUT / 'status.json', dict(phase='complete_ungraded', completed=len(results), total=48,
             truncated=sum(r['truncated'] for r in results), aggregate_request_seconds=sum(r['seconds'] for r in results),
             invocation_wall_seconds=time.monotonic()-campaign_started))
    except Exception as exc:
        save(OUT / 'status.json', dict(phase='failed', error=repr(exc)))
        raise
    finally:
        lock.unlink()


if __name__ == '__main__':
    main()
