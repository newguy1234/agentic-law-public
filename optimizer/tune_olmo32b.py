"""Paired long-prompt throughput sweep; measures prefill separately from loading."""
import hashlib
import json
from pathlib import Path
import random
import statistics
import time

from replay_overnight import BASE, ROOT, read, request, save

OUT = ROOT / 'results/olmo32b_speed_20261013'
MODEL = 'olmo-3.1:32b-instruct'
URL = 'http://127.0.0.1:11434'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    qids = ['ai_paper_37_13', 'physics_6be370d412f6']
    records = [read(BASE / 'contexts_r2' / (qid + '.json')) for qid in qids]
    configs = [(ctx, batch) for ctx in (12288, 16384) for batch in (256, 512, 1024)]
    random.Random(83).shuffle(configs)
    manifest = dict(model=MODEL, configs=configs, questions=qids, output_tokens=128,
        prompt_hashes=[hashlib.sha256(r['variants']['v57']['prompt'].encode()).hexdigest() for r in records],
        note='Each measured prompt follows a different short prompt to avoid long-prefix reuse. Loading excluded from rate metrics.')
    normalized = json.loads(json.dumps(manifest))
    if (OUT / 'manifest.json').exists() and read(OUT / 'manifest.json') != normalized:
        raise RuntimeError('Changed manifest')
    save(OUT / 'manifest.json', normalized)
    rows = read(OUT / 'runs.json') if (OUT / 'runs.json').exists() else []
    for ctx, batch in configs:
        for qid, record in zip(qids, records):
            if any(r['ctx'] == ctx and r['batch'] == batch and r['id'] == qid for r in rows):
                continue
            options = dict(num_ctx=ctx, num_batch=batch, temperature=0, seed=83, num_predict=128)
            save(OUT / 'status.json', dict(phase='benchmarking', ctx=ctx, batch=batch, question=qid, completed=len(rows)))
            request(URL, '/api/generate', dict(model=MODEL, prompt='Cache reset: reply OK.', raw=True,
                    stream=False, keep_alive='30m', options={**options, 'num_predict': 1}))
            started = time.monotonic()
            result = request(URL, '/api/generate', dict(model=MODEL, prompt=record['variants']['v57']['prompt'],
                    raw=True, stream=False, keep_alive='30m', options=options))
            runtime = request(URL, '/api/ps')['models']
            resident = next(m for m in runtime if m['name'] == MODEL)
            row = dict(ctx=ctx, batch=batch, id=qid, seconds=time.monotonic()-started,
                full_gpu=resident['size'] == resident['size_vram'], vram=resident['size_vram'],
                **{k: result.get(k) for k in ('prompt_eval_count','prompt_eval_duration','eval_count','eval_duration','load_duration')})
            if not result.get('done') or not result.get('response'):
                raise RuntimeError('Invalid benchmark response')
            if row['prompt_eval_count'] != record['variants']['v57']['prompt_tokens']:
                raise RuntimeError('Prompt was truncated or tokenization changed')
            row['prefill_tps'] = row['prompt_eval_count'] * 1e9 / row['prompt_eval_duration']
            row['decode_tps'] = row['eval_count'] * 1e9 / row['eval_duration']
            rows.append(row)
            save(OUT / 'runs.json', rows)
            print(json.dumps(row), flush=True)
    summary = []
    for ctx, batch in configs:
        group = [r for r in rows if r['ctx'] == ctx and r['batch'] == batch]
        summary.append(dict(num_ctx=ctx, num_batch=batch, full_gpu=all(r['full_gpu'] for r in group),
            mean_seconds=statistics.mean(r['seconds'] for r in group),
            prefill_tps=statistics.mean(r['prefill_tps'] for r in group),
            decode_tps=statistics.mean(r['decode_tps'] for r in group)))
    summary.sort(key=lambda r:r['mean_seconds'])
    save(OUT / 'summary.json', summary)
    winner = next(r for r in summary if r['full_gpu'])
    save(OUT / 'selected.json', winner)
    save(OUT / 'status.json', dict(phase='complete', calls=len(rows), selected=winner))
    print('SELECTED', json.dumps(winner), flush=True)


if __name__ == '__main__':
    main()
