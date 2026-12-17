"""Physics reranker diagnostic on labelled Accel-IR candidate pools, not end-to-end QA."""
import csv
import hashlib
import json
import math
import os
from collections import defaultdict,Counter
from pathlib import Path
import re
import time

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/overnight_v58_20261012/physics_ranking'
os.environ.setdefault('HF_HUB_OFFLINE','1')
os.environ.setdefault('OMP_NUM_THREADS','2')


def terms(text):
    return re.findall(r'[a-z0-9]+',text.casefold())


def window(question,text):
    if len(text)<=1500:
        return text
    stop={'the','and','for','with','what','which','that','this','from','are','was','how','does','can','of','to','in','a','is','on'}
    q=set(terms(question))-stop
    # Select from source text only. No answer or relevance label enters this transformation.
    spans=[text[i:i+1500] for i in range(0,max(1,len(text)-1499),750)]
    spans.append(text[-1500:])
    return max(spans,key=lambda s:sum(min(Counter(terms(s))[t],2) for t in q))


def metrics(labels,scores):
    ranked=sorted(range(len(labels)),key=lambda i:(-float(scores[i]),i))
    dcg=sum(labels[i]/math.log2(r+2) for r,i in enumerate(ranked[:5]))
    ideal=sum(v/math.log2(r+2) for r,v in enumerate(sorted(labels,reverse=True)[:5]))
    return dict(ndcg5=dcg/ideal if ideal else None,
                reciprocal_rank=next((1/(r+1) for r,i in enumerate(ranked) if labels[i]),0),
                top1_correct=bool(labels[ranked[0]]),ranking=ranked)


def main():
    import torch
    from sentence_transformers import CrossEncoder
    torch.set_num_threads(2)
    OUT.mkdir(parents=True,exist_ok=True)
    data=ROOT/'data/benchmarks/accel_ir/Accel_IR_expert_core.csv'
    groups=defaultdict(list)
    with data.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            groups[row['Question']].append(row)
    manifest=dict(dataset_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  model='dist/submission_lean_v57_consolidated/rerank_model',
                  note='Pre-specified component comparison in benchmark candidate pools; no answer scoring or corpus retrieval.')
    path=OUT/'manifest.json'
    if path.exists() and json.loads(path.read_text())!=manifest:
        raise RuntimeError('Frozen manifest changed; retain the old results separately.')
    path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    model=CrossEncoder(str(ROOT/manifest['model']),device='cpu')
    resultpath=OUT/'results.json'
    report=json.loads(resultpath.read_text()) if resultpath.exists() else dict(rows=[],excluded_no_positive=0)
    done={r['question'] for r in report['rows']}
    started=time.time()
    for q,rows in groups.items():
        if q in done:
            continue
        labels=[int(r['Label']) for r in rows]
        if not any(labels):
            continue
        texts=[r['chunk_text'] for r in rows]
        pairs=[(q,t[:1500]) for t in texts]+[(q,window(q,t)) for t in texts]
        before=time.time()
        scores=model.predict(pairs,batch_size=8,show_progress_bar=False)
        a,b=scores[:len(rows)],scores[len(rows):]
        report['rows'].append(dict(question=q,n=len(rows),positive=sum(labels),
                                   changed_windows=sum(window(q,t)!=t[:1500] for t in texts),
                                   head=metrics(labels,a),query_window=metrics(labels,b),
                                   seconds=time.time()-before))
        report['excluded_no_positive']=sum(not any(r['Label']=='1' for r in rs) for rs in groups.values())
        report['summary']={name:{metric:sum(r[name][metric] for r in report['rows'])/len(report['rows'])
                                    for metric in ['ndcg5','reciprocal_rank','top1_correct']}
                           for name in ['head','query_window']}
        report['completed_questions']=len(report['rows'])
        report['current_run_seconds']=time.time()-started
        temporary=resultpath.with_suffix('.tmp')
        temporary.write_text(json.dumps(report,indent=2),encoding='utf-8')
        temporary.replace(resultpath)
        print(json.dumps(dict(completed=len(report['rows']),summary=report['summary'])),flush=True)
    print('COMPLETE',flush=True)


if __name__=='__main__':
    main()
