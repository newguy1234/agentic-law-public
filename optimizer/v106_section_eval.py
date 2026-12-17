import os,json,sys,subprocess
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression/section_supplement'
from transformers import AutoTokenizer
t=AutoTokenizer.from_pretrained('allenai/Olmo-3.1-32B-Instruct',local_files_only=True)
rows=json.loads((OUT/'contexts.json').read_text(encoding='utf-8'))
base={r['id']:r for r in json.loads((ROOT/'results/v106_goal/expanded_scidqa/development/contexts_v106.json').read_text(encoding='utf-8'))}
audit=[]
for row in rows:
    n=len(t(row['contexts']['candidate']+row['question']*2,add_special_tokens=False)['input_ids'])
    if n>10500:row['contexts']=base[row['id']]['contexts']
    audit.append(dict(id=row['id'],proposed_tokens=n,reverted=n>10500))
(OUT/'token_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
(OUT/'contexts_guarded.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/v106_goal_eval.py'),'--package',str(ROOT/'results/v106_goal/reference_package'),'--contexts',str(OUT/'contexts_guarded.json'),'--out',str(OUT/'eval')],check=True,cwd=ROOT)
