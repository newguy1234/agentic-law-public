"""Freeze unseen Accel-IR queries; evaluate positive-evidence vs annotated distractors.
Oracle evidence conditions, not end-to-end retrieval or a source-disjoint dev benchmark.
"""
import csv,json,hashlib,sys,subprocess,os
from pathlib import Path
from collections import defaultdict
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression/accel_diagnostic'
norm=lambda s:' '.join(s.lower().split())
def walk(x):
    if isinstance(x,dict):
        if isinstance(x.get('question'),str):yield norm(x['question'])
        for v in x.values():yield from walk(v)
    elif isinstance(x,list):
        for v in x:yield from walk(v)
def main():
    OUT.mkdir(exist_ok=True)
    source=ROOT/'data/benchmarks/accel_ir/Accel_IR_expert_core.csv'
    rows=list(csv.DictReader(source.open(encoding='utf-8-sig')));groups=defaultdict(list)
    for i,r in enumerate(rows):groups[norm(r['Question'])].append((i,r))
    files=list((ROOT/'results/evaluator_v2_20261014').glob('dev*.json'))+[ROOT/'results/requirements_gold/gold.json',ROOT/'results/v60/pool.json',ROOT/'results/v106_overnight_20261019/inventory.json']
    seen=set();hashes={}
    for f in files:
        if f.exists():seen.update(walk(json.loads(f.read_text(encoding='utf-8'))));hashes[str(f.relative_to(ROOT))]=hashlib.sha256(f.read_bytes()).hexdigest()
    used={r['Referenced_file(s)'] for r in rows if norm(r['Question']) in seen}
    dev=[];holdout=[];excluded=[];manifest=[]
    for q,group in sorted(groups.items()):
        if q in seen:continue
        first=group[0][1];rid='accel_new_'+str(group[0][0]);references={norm(r['Answer']) for _,r in group}
        positive=[(i,r) for i,r in group if r['Label']=='1' and r['chunk_text'].strip()]
        record=dict(id=rid,domain='DONES',question=first['Question'],reference=first['Answer'])
        disjoint=all(r['Referenced_file(s)'] not in used for _,r in group)
        if disjoint:holdout.append(record);continue
        if len(references)!=1 or not positive:excluded.append(dict(id=rid,reason='conflicting references or no positive passage'));continue
        make=lambda pairs:'\n\n'.join('[Passage '+str(n+1)+']\n'+r['chunk_text'] for n,(_,r) in enumerate(pairs))
        dev.append((record,make(positive),make(group)))
        manifest.append(dict(id=rid,csv_rows=[i for i,_ in group],positive_rows=[i for i,_ in positive],referenced_files=first['Referenced_file(s)']))
    for mode,index in [('positive',1),('mixed',2)]:
        records=[dict(r[0],contexts={'candidate':r[index]}) for r in dev]
        (OUT/(mode+'.json')).write_text(json.dumps(records,indent=2),encoding='utf-8')
    (OUT/'holdout.json').write_text(json.dumps(holdout,indent=2),encoding='utf-8')
    (OUT/'manifest.json').write_text(json.dumps(dict(source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),exclusions=hashes,development=manifest,holdout_ids=[r['id'] for r in holdout],excluded=excluded,limitation='Positive includes partially relevant expert labels; not proof of complete evidence. Unseen relative to inventoried sets only;21 dev source-overlap,2 holdout source-disjoint relative to those sets.'),indent=2),encoding='utf-8')
    print('development',len(dev),'holdout',len(holdout),'excluded',len(excluded),flush=True)
    # Ensure prompt budget before GPU evaluation; do not truncate evidence silently.
    from transformers import AutoTokenizer
    t=AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct',local_files_only=True)
    for mode in ('positive','mixed'):
        rs=json.loads((OUT/(mode+'.json')).read_text(encoding='utf-8'))
        assert all(len(t(r['contexts']['candidate']+r['question']*2,add_special_tokens=False)['input_ids'])<10500 for r in rs),'Overbudget: inspect before proceeding'
        subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/v106_goal_eval.py'),'--package',str(ROOT/'results/v106_goal/reference_package'),'--contexts',str(OUT/(mode+'.json')),'--out',str(OUT/('eval_'+mode))],check=True,cwd=ROOT)
if __name__=='__main__':main()
