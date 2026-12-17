"""CPU-only library ablation with repeated baseline to expose build drift."""
import os,sys,subprocess,shutil,json,hashlib
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/v108_regression/library_isolation'
OUT.mkdir(exist_ok=True)
base=ROOT/'results/v108_regression/package_v106'
candidate=OUT/'package_library_only'
if not candidate.exists():
 shutil.copytree(base,candidate,ignore=shutil.ignore_patterns('__pycache__','.corpus_cache*'))
 shutil.copy2(ROOT/'results/v108_regression/package_v108/papers.db',candidate/'papers.db')
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
diffs=[p.name for p in base.iterdir() if p.is_file() and (candidate/p.name).exists() and h(p)!=h(candidate/p.name)]
assert diffs==['papers.db'],diffs
(OUT/'manifest.json').write_text(json.dumps(dict(changed_files=diffs,baseline_db=h(base/'papers.db'),candidate_db=h(candidate/'papers.db'),limitation='Independent builds can drift; repeat baseline is a noise control, not proof of causal score effects.'),indent=2),encoding='utf-8')
for name,package in [('base_a',base),('library',candidate),('base_b',base)]:
 output=OUT/(name+'.json')
 if output.exists():continue
 subprocess.run([sys.executable,'-u',str(ROOT/'optimizer/dev_contexts.py'),'--package',str(package),'--corpus',str(ROOT/'data/eval_corpus/public_complete'),'--questions',str(ROOT/'results/evaluator_v2_20261014/dev_samples25.json'),'--out',str(output),'--set',"DEVICE='cpu'"],check=True,cwd=ROOT)
print('COMPLETE library-only context control',flush=True)
