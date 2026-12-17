"""Requests-only answer worker: run after context preparation exits to release retrieval memory."""
import hashlib
import json
from pathlib import Path
import time
import urllib.request

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'results/overnight_v58_20261012'
CONTEXTS=BASE/'contexts_r2'
OUT=BASE/'answers'


def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    tmp.replace(path)


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    status=json.loads((CONTEXTS/'status.json').read_text())
    if status['phase']!='complete':
        raise RuntimeError('Context preparation must finish and exit before generation.')
    summary=json.loads((CONTEXTS/'summary.json').read_text())
    def eligible(name):
        return all(s[name]['hit']>=s['v57']['hit'] and s[name]['coverage']>=s['v57']['coverage'] for s in summary.values())
    candidate='compact6k' if eligible('compact6k') else ('compact9k' if eligible('compact9k') else None)
    if candidate is None:
        save(OUT/'status.json',dict(phase='no_retrieval_candidate',reason='Neither candidate preserves both domain retrieval metrics. No answer run.'))
        return
    manifest=json.loads((CONTEXTS/'manifest.json').read_text())
    selected=[]
    for domain in sorted(summary):
        papers=set()
        for q in manifest['questions']:
            if q['domain']!=domain or q['paper'] in papers:
                continue
            selected.append(q)
            papers.add(q['paper'])
            if len(papers)==4:
                break
    config=dict(candidate=candidate,model='olmo-3:7b-instruct',questions=[q['id'] for q in selected],
                generation_context=manifest['generation_context'],
                context_manifest_sha256=hashlib.sha256((CONTEXTS/'manifest.json').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                note='Eight-question diagnostic, four unique sources per domain. Not an unseen final holdout or competition prediction.')
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text())!=config:
        raise RuntimeError('Answer manifest changed; preserve earlier outputs.')
    save(OUT/'manifest.json',config)
    save(OUT/'questions.json',[dict(id=q['id'],domain=q['domain'],question=q['question'],answer=q['reference'],question_type='diagnostic') for q in selected])
    for i,q in enumerate(selected):
        context=json.loads((CONTEXTS/(q['id']+'.json')).read_text(encoding='utf-8'))
        for name in (['v57',candidate] if i%2==0 else [candidate,'v57']):
            path=OUT/f'answers_{name}.json'
            payload=json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(package=name,results=[])
            if any(r['id']==q['id'] for r in payload['results']):
                continue
            save(OUT/'status.json',dict(phase='generating',question=q['id'],variant=name,question_number=i+1,total_questions=len(selected)))
            prompt=context['variants'][name]['prompt']
            body=dict(model=config['model'],prompt=prompt,raw=True,stream=False,keep_alive='5m',
                      options=dict(temperature=0,seed=83,num_ctx=config['generation_context'],num_batch=64,num_thread=4,num_predict=2048))
            request=urllib.request.Request('http://127.0.0.1:11434/api/generate',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            start=time.time()
            with urllib.request.urlopen(request,timeout=1500) as response:
                result=json.load(response)
            if result.get('error') or not result.get('response','').strip():
                raise RuntimeError('No valid answer: '+str(result.get('error','empty output')))
            answer=dict(id=q['id'],domain=q['domain'],question_type='diagnostic',answer=result['response'],
                        seconds=time.time()-start,done_reason=result.get('done_reason'),
                        prompt_eval_count=result.get('prompt_eval_count'),eval_count=result.get('eval_count'),
                        prompt_eval_duration=result.get('prompt_eval_duration'),eval_duration=result.get('eval_duration'),
                        truncated=result.get('done_reason')=='length')
            payload['results'].append(answer)
            save(path,payload)
            print(json.dumps({k:v for k,v in answer.items() if k!='answer'}),flush=True)
    save(OUT/'status.json',dict(phase='answers_complete_ungraded',candidate=candidate,
                              next='Inspect truncation/errors; calibrate judge and grade both domains before drawing conclusions.'))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'status.json',dict(phase='failed',error=repr(exc),note='Saved answers retained; no automatic retry or success claim.'))
        raise
