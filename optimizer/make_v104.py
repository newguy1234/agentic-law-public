"""v104 = v93_base with a stronger cross-encoder: BAAI/bge-reranker-base (XLM-R base, 278M) instead of the 6-layer
MiniLM ms-marco cross-encoder (22M). Literature: RAGChecker (NeurIPS 2024) -- retriever quality is the first lever, and
generation noise sensitivity grows with hard negatives (Jin et al., ICLR 2025), which a better reranker demotes.
All rerank uses in main.py are rank-based (sort / drop lowest fraction), so the score scale change is harmless.
Weights are saved in fp16 (~556 MB) to stay under the 1 GB package limit; transformers upcasts them on load.

    python optimizer/make_v104.py
"""
import os
import shutil
import subprocess
import sys
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # never touch the GPU while Ollama holds it
os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]


def main():
    from sentence_transformers import CrossEncoder
    src, dst = ROOT / 'dist/submission_v93_base_candidate', ROOT / 'dist/submission_v104_bgererank_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    out = dst / 'rerank_model'
    shutil.rmtree(out)
    ce = CrossEncoder('BAAI/bge-reranker-base', device='cpu', max_length=512)
    ce.model.half()
    ce.save(str(out), safe_serialization=True)
    for junk in out.glob('*.bin'):
        junk.unlink()
    size = sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6
    print(f'rerank_model saved: {size:.0f} MB')
    test = CrossEncoder(str(out), device='cpu')
    s = test.predict([('what cools the lithium loop', 'The heat exchanger removes heat from the lithium loop.'),
                      ('what cools the lithium loop', 'Mamba is a selective state space model.')])
    print('sanity scores (relevant > irrelevant):', s)
    assert s[0] > s[1]
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
