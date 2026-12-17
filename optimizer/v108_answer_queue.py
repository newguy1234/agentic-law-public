import subprocess,sys,json,urllib.request
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression'
metadata={}
for endpoint in ('version','tags'):
    with urllib.request.urlopen('http://127.0.0.1:11435/api/'+endpoint,timeout=10) as r: metadata[endpoint]=json.load(r)
(OUT/'server_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
for name,package,contexts in [
 ('frozen_on','package_v108','frozen_on_contexts.json'),
 ('frozen_off','package_v108','frozen_off_contexts.json'),
 ('v106_samples25','package_v106','contexts_samples25_v106.json'),
 ('v108_samples25','package_v108','contexts_samples25_v108.json'),
 ('v108_no_numbers_samples25','package_v108','contexts_samples25_v108_no_number_protect.json')]:
    print('START',name,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/v106_goal_eval.py'),'--package',str(OUT/package),
      '--contexts',str(OUT/contexts),'--out',str(OUT/('eval_'+name))],cwd=ROOT,check=True)
print('QUEUE COMPLETE',flush=True)
