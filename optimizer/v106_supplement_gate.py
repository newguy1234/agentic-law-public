"""Predeclared gate: supplemental maximum CE score must exceed baseline maximum by 0.5.
Selection uses question and evidence only; development labels are consulted only for posthoc evaluation.
"""
import os,sys,re,json
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parents[1]
PKG=ROOT/'results/v106_goal/reference_package'
sys.path.insert(0,str(PKG))
import main as m
m.DEVICE='cpu'
from reranker import rerank_texts
OUT=ROOT/'results/v108_regression/section_gate'
OUT.mkdir(exist_ok=True)
load=lambda p:json.loads(p.read_text(encoding='utf-8'))
base=load(ROOT/'results/v106_goal/expanded_scidqa/development/contexts_v106.json')
variant={r['id']:r for r in load(ROOT/'results/v108_regression/section_excerpt/contexts_guarded.json')}
supplements={r['id']:r for r in load(ROOT/'results/v108_regression/section_excerpt/selection.json')}
def blocks(text):
    text=re.sub(r'(?m)^\[D\d+\][^\n]*\n','',text)
    return [p[:1500] for p in text.split('\n\n') if len(p)>80]
rows=[];audit=[]
for r in base:
    i=r['id'];v=variant[i];accept=False
    if i in supplements and r['contexts']!=v['contexts']:
        q=re.sub(r"^In the paper '[^']+',\s*",'',r['question'])
        a=blocks(r['contexts']['candidate']);b=blocks(supplements[i]['text'])
        if a and b:
            scores=rerank_texts(q,a+b,'cpu');old=float(max(scores[:len(a)]));new=float(max(scores[len(a):]));accept=new>old+0.5
            audit.append(dict(id=i,baseline_max=old,supplement_max=new,margin=new-old,accept=accept))
    rows.append(v if accept else r)
    (OUT/'scores.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
(OUT/'contexts.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
a={r['id']:r for r in load(ROOT/'results/v108_regression/expanded_eval_v106/results.json')}
b={r['id']:r for r in load(ROOT/'results/v108_regression/section_excerpt/eval/results.json')}
accepted={r['id'] for r in audit if r['accept']};results=[b[r['id']] if r['id'] in accepted else a[r['id']] for r in base]
summary=dict(accepted=sorted(accepted),baseline_correct=sum(r['correct'] for r in a.values()),candidate_correct=sum(r['correct'] for r in results),gains=[r['id'] for r in results if r['correct'] and not a[r['id']]['correct']],losses=[r['id'] for r in results if a[r['id']]['correct'] and not r['correct']],limitation='Reuses exact prior-context answers; development policy evaluation, not fresh inference or independent validation.')
(OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
print(json.dumps(summary),flush=True)
