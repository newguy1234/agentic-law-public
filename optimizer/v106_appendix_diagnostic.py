from pathlib import Path
import subprocess,sys
ROOT=Path(__file__).resolve().parents[1]
for mode in ('minimal','appendix_first'):
 subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/v106_goal_eval.py'),'--package',str(ROOT/'results/v106_goal/reference_package'),'--contexts',str(ROOT/'results/v108_regression/appendix_diagnostic'/(mode+'.json')),'--out',str(ROOT/'results/v108_regression/appendix_diagnostic'/('eval_'+mode))],check=True,cwd=ROOT)
