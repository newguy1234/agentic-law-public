"""Two post-hoc development diagnostics; never an aggregate accuracy estimate."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'results/corpus_breadth_20261012/paired_recall'
OUT=ROOT/'results/corpus_breadth_20261012/targeted_answers'
IDS=['physics_a3aa37602ba1','physics_e136808086e8']


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=dict(ids=IDS,model='olmo-3:7b-instruct',
        contexts={qid:hashlib.sha256((BASE/(qid+'.json')).read_bytes()).hexdigest() for qid in IDS},
        note='Post-hoc selected SRW and lithium development cases where manual inspection found added answer support. References never enter prompts. Compare saved V57 answers; not randomized timing or independent validation.',
        options=dict(temperature=0,seed=83,num_ctx=16384,num_batch=64,num_thread=4,num_predict=2048))
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text())!=manifest:
        raise RuntimeError('Manifest changed.')
    save(OUT/'manifest.json',manifest)
    for qid in IDS:
        path=OUT/(qid+'.json')
        if path.exists():continue
        r=json.loads((BASE/(qid+'.json')).read_text())
        if r['prompt_tokens']+2048>16384:raise RuntimeError('Context exceeds allowance.')
        save(OUT/'status.json',dict(phase='generating',question=qid,total=2))
        request=urllib.request.Request('http://127.0.0.1:11434/api/generate',
            data=json.dumps(dict(model=manifest['model'],prompt=r['prompt'],raw=True,stream=False,
                                 keep_alive='5m',options=manifest['options'])).encode(),headers={'Content-Type':'application/json'})
        start=time.time()
        with urllib.request.urlopen(request,timeout=1500) as response:result=json.load(response)
        if result.get('error') or not result.get('response','').strip():raise RuntimeError('Invalid model response')
        save(path,dict(id=qid,question=r['question'],answer=result['response'],seconds=time.time()-start,
                       done_reason=result.get('done_reason'),prompt_eval_count=result.get('prompt_eval_count'),
                       eval_count=result.get('eval_count')))
        print(qid,'saved',flush=True)
    save(OUT/'status.json',dict(phase='complete_unreviewed',completed=2,total=2))


if __name__=='__main__':
    try:main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'status.json',dict(phase='failed',error=repr(exc)))
        raise
