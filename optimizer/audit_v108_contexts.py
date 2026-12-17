"""Fresh CPU context controls for the reported v108 competition regression."""
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/v108_regression'
os.environ['CUDA_VISIBLE_DEVICES'] = ''


def main():
    for version, source in [('v106', 'submission_v106_derivegated_candidate'),
                            ('v108', 'submission_v108_martin_chavez_candidate')]:
        package = OUT / ('package_' + version)
        if not package.exists():
            shutil.copytree(ROOT/'dist'/source, package,
                            ignore=shutil.ignore_patterns('__pycache__', '.corpus_cache*'))
    for name, version, extra in [('v106', 'v106', []), ('v108', 'v108', []),
                                 ('v108_no_number_protect', 'v108', ['--set', 'PRUNE_PROTECT_NUMBERS=False'])]:
        output = OUT / ('contexts_samples25_' + name + '.json')
        print('START', name, flush=True)
        subprocess.run([sys.executable, '-u', str(ROOT/'optimizer/dev_contexts.py'),
                        '--package', str(OUT/('package_'+version)),
                        '--corpus', str(ROOT/'data/eval_corpus/public_complete'),
                        '--questions', str(ROOT/'results/evaluator_v2_20261014/dev_samples25.json'),
                        '--out', str(output), '--set', "DEVICE='cpu'", *extra],
                       cwd=ROOT, check=True, env=os.environ.copy())
    print('COMPLETE: contexts only, no answer-score claim', flush=True)


if __name__ == '__main__':
    main()
