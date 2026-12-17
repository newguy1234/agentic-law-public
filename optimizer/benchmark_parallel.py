"""Measure two simultaneous long-prompt completions on the dedicated server."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import json
import time
from replay_overnight import BASE, ROOT, read, request, save

OUT=ROOT/'results/olmo32b_speed_20261013'
MODEL='olmo-3.1:32b-instruct'
URL='http://127.0.0.1:11435'


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--cache-type',choices=['f16','q8_0'],default='f16')
    args=parser.parse_args()
    # Previous serial benchmark must be complete before releasing its allocation.
    if read(OUT/'status.json')['phase']!='complete':
        raise RuntimeError('Serial benchmark must finish first')
    request('http://127.0.0.1:11434','/api/generate',dict(model=MODEL,keep_alive=0))
    chosen=read(OUT/'selected.json')
    options=dict(num_ctx=chosen['num_ctx'],num_batch=chosen['num_batch'],temperature=0,seed=83,num_predict=128)
    records=[read(BASE/'contexts_r2'/(qid+'.json')) for qid in ('ai_paper_37_13','physics_6be370d412f6')]
    def run(prompt):
        return request(URL,'/api/generate',dict(model=MODEL,prompt=prompt,raw=True,stream=False,keep_alive='30m',options=options))
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for iteration in range(2):
            # A short reset does not evict Ollama's retained prompt checkpoints.
            # Unload between repeats so both pairs measure uncached long prompts.
            request(URL,'/api/generate',dict(model=MODEL,keep_alive=0))
            list(pool.map(run,['Cache reset: output OK.','Different reset: output YES.']))
            started=time.monotonic()
            responses=list(pool.map(run,[r['variants']['v57']['prompt'] for r in records]))
            elapsed=time.monotonic()-started
            for response,record in zip(responses,records):
                if not response.get('done') or response['prompt_eval_count']!=record['variants']['v57']['prompt_tokens']:
                    raise RuntimeError('Invalid or truncated parallel response')
            loaded=next(m for m in request(URL,'/api/ps')['models'] if m['name']==MODEL)
            row=dict(iteration=iteration,seconds=elapsed,fresh_cache=True,full_gpu=loaded['size']==loaded['size_vram'],vram=loaded['size_vram'],
                     generated_tokens=sum(r['eval_count'] for r in responses),
                     responses=[{k:r.get(k) for k in ('prompt_eval_count','prompt_eval_duration','eval_count','eval_duration')} for r in responses])
            rows.append(row)
            save(OUT/('parallel_runs.json' if args.cache_type=='f16' else 'parallel_q8_runs.json'),rows)
            print(json.dumps(row),flush=True)
    seconds=sum(r['seconds'] for r in rows)/len(rows)
    selected=dict(**chosen,url=URL,parallel=2,cache_type=args.cache_type,paired_seconds=seconds,serial_paired_seconds=chosen['mean_seconds']*2,
                  throughput_gain=chosen['mean_seconds']*2/seconds)
    if not all(r['full_gpu'] for r in rows) or selected['throughput_gain']<1.05:
        selected.update(url='http://127.0.0.1:11434',parallel=1,cache_type='f16')
        request(URL,'/api/generate',dict(model=MODEL,keep_alive=0))
    save(OUT/'runtime_selected.json',selected)
    print('RUNTIME',json.dumps(selected),flush=True)


if __name__=='__main__':
    main()
