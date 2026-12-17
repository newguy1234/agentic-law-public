import subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
for name,package,context in [('v106','reference_package','contexts_v106.json'),('exact_source','exact_source_candidate','contexts_exact_source.json')]:
    print('START',name,flush=True)
    subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/v106_goal_eval.py'),
      '--package',str(ROOT/'results/v106_goal'/package),
      '--contexts',str(ROOT/'results/v106_goal/expanded_scidqa/development'/context),
      '--out',str(ROOT/'results/v108_regression'/('expanded_eval_'+name))],cwd=ROOT,check=True)
print('COMPLETE',flush=True)
