"""Apply both pruning policies to identical passages and cached relevance scores."""
import os,sys,json,time
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression'
sys.path.insert(0,str(OUT/'package_v108'))
import main as m
import reranker
m.DEVICE='cpu'
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct',local_files_only=True)
original=m._prune_context
score_original=reranker.rerank_texts
scores={}
def cached_scores(question,texts,device):
    key=(question,tuple(texts),device)
    if key not in scores: scores[key]=score_original(question,texts,device)
    return scores[key]
reranker.rerank_texts=cached_scores
records=[]
def compare(question,context):
    m.PRUNE_PROTECT_NUMBERS=True
    on=original(question,context)
    m.PRUNE_PROTECT_NUMBERS=False
    off=original(question,context)
    m.PRUNE_PROTECT_NUMBERS=True
    records.append(dict(question=question,preprune=context,on=on,off=off))
    return on
m._prune_context=compare
rows=json.loads((ROOT/'results/v106_overnight_20261019/inventory.json').read_text(encoding='utf-8'))['rows']
for row in rows:
    count=len(records)
    m._build_context(row['question'],str(ROOT/'data/eval_corpus/public_complete'),tok)
    assert len(records)==count+1
    records[-1].update(id=row['suite']+'__'+row['id'],domain=row['domain'],reference=row['reference'])
    scores.clear()
    if row['id']=='sample_09': assert records[-1]['on']==records[-1]['off'], 'No-anchor control changed'
    (OUT/'frozen_prune190.json').write_text(json.dumps(records,indent=2,ensure_ascii=False),encoding='utf-8')
    print(row['id'],'changed',records[-1]['on']!=records[-1]['off'],flush=True)
print('COMPLETE',len(records),flush=True)
