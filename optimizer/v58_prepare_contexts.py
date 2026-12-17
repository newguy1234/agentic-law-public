"""Prepare frozen physics+AI contexts in a process that exits before any answer model loads."""
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import shutil
import time
from collections import defaultdict

ROOT=Path(__file__).resolve().parent.parent
OUT=ROOT/'results/overnight_v58_20261012/contexts_r2'
PREVIOUS=ROOT/'results/overnight_v58_20261012/contexts'
PACKAGE=ROOT/'dist/submission_lean_v57_consolidated'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ.setdefault('OMP_NUM_THREADS','2')
sys.path.insert(0,str(PACKAGE))


def save(path,value):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)


def shingle(text):
    words=re.findall(r'[a-z0-9]+',text.lower())
    return {' '.join(words[i:i+6]) for i in range(max(0,len(words)-5))}


def questions():
    raw=json.loads((ROOT/'data/benchmarks/qasa/testset_answerable_1554_v1.1.json').read_text(encoding='utf-8'))
    paths={p.stem for p in (ROOT/'data/benchmarks/qasa/pdfs').glob('*.pdf')}
    pool=[q for q in raw.values() if q.get('arxiv_id','').strip().replace('/','_') in paths
          and q.get('composition','').strip() and any(len(e.get('context','').split())>=15 for e in q.get('evidential_info',[]))]
    random.Random(83).shuffle(pool)
    output=[]
    seen=set()
    for q in pool:
        if q['arxiv_id'] in seen:
            continue
        seen.add(q['arxiv_id'])
        output.append(dict(id=f"ai_{q['paper_id']}_{q['question_id']}",domain='AI-QASA',question=q['question'],
            reference=q['composition'],paper=q['arxiv_id'],
            evidence=[e['context'] for e in q['evidential_info'] if len(e.get('context','').split())>=15],
            corpus=str(ROOT/'data/benchmarks/qasa/pdfs')))
        if len(output)==40:
            break
    with (ROOT/'data/benchmarks/accel_ir/Accel_IR_expert_core.csv').open(encoding='utf-8-sig',newline='') as f:
        groups=defaultdict(list)
        for row in csv.DictReader(f):
            groups[row['Question']].append(row)
    physics=[(q,rows) for q,rows in groups.items() if any(r['Label']=='1' for r in rows)]
    random.Random(83).shuffle(physics)
    for q,rows in physics[:40]:
        output.append(dict(id='physics_'+hashlib.sha256(q.encode()).hexdigest()[:12],domain='Physics-AccelIR',
            question=q,reference=rows[0]['Answer'],paper=rows[0]['Referenced_file(s)'],
            evidence=[r['chunk_text'] for r in rows if r['Label']=='1'],
            corpus=str(ROOT/'data/manual_pdfs/benchmark_sources')))
    return output


def main():
    import torch
    torch.set_num_threads(2)
    import main as submission
    from transformers import AutoTokenizer
    from evidence_compaction import install
    OUT.mkdir(parents=True,exist_ok=True)
    qs=questions()
    variants={'v57':(False,9000),'compact9k':(True,9000),'compact6k':(True,6000)}
    manifest=dict(variants=variants,questions=qs,model='olmo-3:7b-instruct',generation_context=16384,
                  hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in list(PACKAGE.glob('*.py'))+[Path(__file__),ROOT/'optimizer/evidence_compaction.py']},
                  corpus_files={q['corpus']:[dict(file=str(p),size=p.stat().st_size,mtime=p.stat().st_mtime_ns)
                      for p in sorted(Path(q['corpus']).glob('*.pdf'))] for q in qs},
                  note='Pre-specified diagnostic development sets. Not pristine holdouts; both datasets were inspected earlier. No automatic promotion.')
    path=OUT/'manifest.json'
    normalized=json.loads(json.dumps(manifest))
    previous=json.loads((PREVIOUS/'manifest.json').read_text(encoding='utf-8'))
    for field in ('variants','questions','corpus_files'):
        if previous[field]!=normalized[field]:
            raise RuntimeError('Cannot reuse contexts: changed '+field)
    for filename,digest in previous['hashes'].items():
        if filename != str(Path(__file__).relative_to(ROOT)) and normalized['hashes'].get(filename)!=digest:
            raise RuntimeError('Cannot reuse contexts: changed '+filename)
    manifest['resumed_from_manifest_sha256']=hashlib.sha256((PREVIOUS/'manifest.json').read_bytes()).hexdigest()
    normalized=json.loads(json.dumps(manifest))
    if path.exists() and json.loads(path.read_text())!=normalized:
        raise RuntimeError('Manifest differs; preserve old run and choose a new output directory.')
    save(path,manifest)
    for q in qs:
        old=PREVIOUS/(q['id']+'.json')
        target=OUT/old.name
        if old.exists() and not target.exists():
            shutil.copy2(old,target)
    save(OUT/'status.json',dict(phase='preparing',completed=0,total=len(qs)))
    tokenizer=AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct',local_files_only=True)
    submission.DEVICE='cpu'
    install(submission)
    # Cache identical retrieval/reranking work per question. Copy outputs because selectors attach metadata.
    original_search=submission._multiquery_hits
    original_rerank=submission.rerank
    searches={}
    reranks={}
    def search(db,queries,k,max_per_paper,boost_any=()):
        key=(id(db),tuple(queries),k,max_per_paper,boost_any)
        if key not in searches:
            searches[key]=original_search(db,queries,k,max_per_paper,boost_any)
        return copy.deepcopy(searches[key])
    def rerank(query,hits,**kwargs):
        key=(query,tuple((h.get('source'),h['id'],h['text']) for h in hits),tuple(sorted(kwargs.items())))
        if key not in reranks:
            reranks[key]=original_rerank(query,hits,**kwargs)
        return copy.deepcopy(reranks[key])
    submission._multiquery_hits=search
    submission.rerank=rerank
    timings=[]
    for i,q in enumerate(qs):
        target=OUT/(q['id']+'.json')
        if target.exists():
            continue
        searches.clear()
        reranks.clear()
        gold=[shingle(e) for e in q['evidence']]
        record=dict(question={k:v for k,v in q.items() if k!='evidence'},variants={})
        for name,(compact,budget) in variants.items():
            submission.COMPACT_SELECTED=compact
            submission.RETRIEVAL_CONTEXT_TOKENS=budget
            submission._CONTEXT_SELECTION_CACHE.clear()
            started=time.time()
            context=submission._build_context(q['question'],q['corpus'],tokenizer)
            seconds=time.time()-started
            retrieved=shingle(context)
            found=[len(g & retrieved)/len(g)>=.5 if g else False for g in gold]
            messages=[dict(role='system',content=submission.LEAN_PROMPT),
                      dict(role='user',content=submission._lean_user(q['question'],context))]
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
            prompt_tokens=len(tokenizer(prompt,add_special_tokens=False)['input_ids'])
            if prompt_tokens+2048>16384:
                raise RuntimeError('Rendered prompt plus output exceeds the generation context limit.')
            record['variants'][name]=dict(context=context,prompt=prompt,prompt_tokens=prompt_tokens,
                evidence_hit=any(found),evidence_coverage=sum(found)/len(found),seconds=seconds)
        save(target,record)
        save(OUT/'status.json',dict(phase='preparing',completed=i+1,total=len(qs),last_question=q['id']))
        print(f"{i+1}/{len(qs)} {q['domain']} {q['id']}",flush=True)
    records=[json.loads((OUT/(q['id']+'.json')).read_text(encoding='utf-8')) for q in qs]
    summary={}
    for domain in sorted({q['domain'] for q in qs}):
        rows=[r for r in records if r['question']['domain']==domain]
        summary[domain]={name:dict(n=len(rows),hit=sum(r['variants'][name]['evidence_hit'] for r in rows)/len(rows),
            coverage=sum(r['variants'][name]['evidence_coverage'] for r in rows)/len(rows),
            mean_prompt_tokens=sum(r['variants'][name]['prompt_tokens'] for r in rows)/len(rows)) for name in variants}
    save(OUT/'summary.json',summary)
    save(OUT/'status.json',dict(phase='complete',completed=len(qs),summary=summary,
                              note='Timing includes indexing for first calls and caching for later variants; not comparable runtime evidence.'))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'status.json',dict(phase='failed',error=repr(exc)))
        raise
