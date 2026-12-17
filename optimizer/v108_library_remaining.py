import os,sys,subprocess
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
R=Path(__file__).resolve().parents[1];O=R/'results/v108_regression/library_isolation'
for mode,pkg in [('base','results/v108_regression/package_v106'),('library','results/v108_regression/library_isolation/package_library_only')]:
 output=O/('remaining165_'+mode+'.json')
 subprocess.run([sys.executable,'-u',str(R/'optimizer/dev_contexts.py'),'--package',str(R/pkg),'--corpus',str(R/'data/eval_corpus/public_complete'),'--questions',str(O/'remaining165_questions.json'),'--out',str(output),'--set',"DEVICE='cpu'"],cwd=R,check=True)
print('COMPLETE remaining165 library contexts',flush=True)
