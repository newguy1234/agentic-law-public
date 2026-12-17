"""Frozen V57 code, expanded DB + ordinary supplementation versus saved V57 contexts."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import time

ROOT=Path(__file__).resolve().parent.parent
BASE=ROOT/'results/overnight_v58_20261012/contexts_r2'
OUT=ROOT/'results/corpus_breadth_20261012/paired_recall'
PACKAGE=ROOT/'dist/submission_lean_v57_consolidated'
SNAPSHOT=ROOT/'data/candidates/papers_v59_eval_frozen.db'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.path.insert(0,str(PACKAGE))


def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    tmp.replace(path)


def shingles(text):
    words=re.findall(r'[a-z0-9]+',text.lower())
    return {' '.join(words[i:i+6]) for i in range(max(0,len(words)-5))}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    baseline=json.loads((BASE/'manifest.json').read_text())
    for name,digest in baseline['hashes'].items():
        if name.replace('\\','/').startswith('dist/submission_lean_v57_consolidated/'):
            if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
                raise RuntimeError('Frozen V57 code changed: '+name)
    for folder,expected in baseline['corpus_files'].items():
        actual=[dict(file=str(p),size=p.stat().st_size,mtime=p.stat().st_mtime_ns) for p in sorted(Path(folder).glob('*.pdf'))]
        if actual!=expected: raise RuntimeError('Supplied corpus changed: '+folder)
    if not SNAPSHOT.exists(): shutil.copy2(ROOT/'submission/papers.db',SNAPSHOT)
    manifest=dict(baseline_manifest_sha256=hashlib.sha256((BASE/'manifest.json').read_bytes()).hexdigest(),
        database_sha256=hashlib.sha256(SNAPSHOT.read_bytes()).hexdigest(),
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        questions=[q['id'] for q in baseline['questions']],ARXIV_K=8,IDENTITY_MATCH=False,
        note='Same frozen V57 code, prompt, supplied corpus and budgets. Changes expanded bundled database (including term expansion) plus ordinary supplementary retrieval. Reuses baseline saved contexts. Development sets previously inspected and source acquisitions guided partly by their gaps; not independent validation or answer accuracy.')
    if (OUT/'manifest.json').exists() and json.loads((OUT/'manifest.json').read_text())!=manifest:
        raise RuntimeError('Manifest differs; preserve earlier run.')
    save(OUT/'manifest.json',manifest)
    save(OUT/'status.json',dict(phase='loading',total=len(baseline['questions'])))
    import torch
    torch.set_num_threads(2)
    import main as submission
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained('allenai/Olmo-3-7B-Instruct',local_files_only=True)
    submission.DEFAULT_DB_PATH=SNAPSHOT
    submission.DEVICE='cpu'
    submission.ARXIV_K=8
    submission.IDENTITY_MATCH=False
    for i,q in enumerate(baseline['questions']):
        target=OUT/(q['id']+'.json')
        if target.exists(): continue
        save(OUT/'status.json',dict(phase='preparing',completed=i,total=len(baseline['questions']),question=q['id']))
        start=time.time()
        context=submission._build_context(q['question'],q['corpus'],tokenizer)
        retrieved=shingles(context)
        gold=[shingles(e) for e in q['evidence']]
        found=[len(g & retrieved)/len(g)>=.5 if g else False for g in gold]
        old=json.loads((BASE/(q['id']+'.json')).read_text())['variants']['v57']
        messages=[dict(role='system',content=submission.LEAN_PROMPT),dict(role='user',content=submission._lean_user(q['question'],context))]
        prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)
        save(target,dict(id=q['id'],domain=q['domain'],question=q['question'],context=context,prompt=prompt,
                        prompt_tokens=len(tokenizer(prompt,add_special_tokens=False)['input_ids']),seconds=time.time()-start,
                        evidence_hit=any(found),evidence_coverage=sum(found)/len(found),
                        baseline_hit=old['evidence_hit'],baseline_coverage=old['evidence_coverage'],baseline_tokens=old['prompt_tokens']))
        print(i+1,q['id'],any(found),old['evidence_hit'],flush=True)
    records=[json.loads((OUT/(q['id']+'.json')).read_text()) for q in baseline['questions']]
    summary={}
    for domain in sorted({r['domain'] for r in records}):
        rows=[r for r in records if r['domain']==domain]
        summary[domain]=dict(n=len(rows),baseline_hit=sum(r['baseline_hit'] for r in rows)/len(rows),
            candidate_hit=sum(r['evidence_hit'] for r in rows)/len(rows),
            baseline_coverage=sum(r['baseline_coverage'] for r in rows)/len(rows),
            candidate_coverage=sum(r['evidence_coverage'] for r in rows)/len(rows),
            gained=[r['id'] for r in rows if r['evidence_hit'] and not r['baseline_hit']],
            lost=[r['id'] for r in rows if r['baseline_hit'] and not r['evidence_hit']])
    save(OUT/'summary.json',summary)
    save(OUT/'status.json',dict(phase='complete_unreviewed',completed=len(records),total=len(records)))
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    try: main()
    except Exception as exc:
        OUT.mkdir(parents=True,exist_ok=True)
        save(OUT/'status.json',dict(phase='failed',error=repr(exc)))
        raise
