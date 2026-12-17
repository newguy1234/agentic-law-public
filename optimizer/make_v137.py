"""v137 = v135 + BAAI/bge-reranker-base for facility-domain questions only (_LIBRARY_DOMAIN); every other question keeps
the MiniLM cross-encoder and stays byte-identical to v135.

Why: v104 (bge for all) gained DONES answers (+4/55, partly noise) and DONES coverage (+0.026) but lost AI (-5/135).
v105 routed by named-paper match, which sent named DONES questions back to MiniLM. Routing by the facility regex keeps
the AI side untouched, in line with the gated-change rule of the ledger.

    python optimizer/make_v137.py
"""
import os
import shutil
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = '-1'  # never touch the GPU while Ollama holds it
os.environ['HF_HUB_OFFLINE'] = '1'
ROOT = Path(__file__).resolve().parents[1]

RERANKER = '''

_models = {}
_active = "rerank_model"


def use(name: str) -> None:
    """Select the bundled cross-encoder directory for the following calls ("rerank_model" or "rerank_model_dones")."""
    global _active
    _active = name if (HERE / name).exists() else "rerank_model"


def _get(device):
    if _active not in _models:
        from sentence_transformers import CrossEncoder
        _models[_active] = CrossEncoder(str(HERE / _active), device=device)
    return _models[_active]
'''
OLD_RT = '''    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        _model = CrossEncoder(str(RERANK_MODEL_DIR), device=device)
    return _model.predict('''
NEW_RT = '''    return _get(device).predict('''
OLD_MAIN = '''def _build_context(question: str, corpus_dir: str, tokenizer) -> str:
    corpus, knowledge = _retrievers(corpus_dir)
'''
NEW_MAIN = '''def _build_context(question: str, corpus_dir: str, tokenizer) -> str:
    try:  # facility questions rerank with bge-reranker-base, everything else keeps MiniLM
        import reranker as _rr
        _rr.use("rerank_model_dones" if ROUTED_RERANK and _LIBRARY_DOMAIN.search(question) else "rerank_model")
    except Exception as e:
        print(f"[rag] reranker routing skipped: {e!r}")
    corpus, knowledge = _retrievers(corpus_dir)
'''
OLD_FLAG = 'ROUTED_STOP = True'
NEW_FLAG = 'ROUTED_RERANK = True  # bge-reranker-base for _LIBRARY_DOMAIN questions (v137)\nROUTED_STOP = True'


def main():
    from sentence_transformers import CrossEncoder
    src, dst = ROOT / 'dist/submission_v135_v134_routedstop_candidate', ROOT / 'dist/submission_v137_v135_donesrerank_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    r = dst / 'reranker.py'
    s = r.read_text(encoding='utf-8-sig')
    assert s.count(OLD_RT) == 1
    r.write_text(s.replace(OLD_RT, NEW_RT).replace('\n\ndef load_config()', RERANKER + '\n\ndef load_config()', 1), encoding='utf-8')
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_MAIN) == 1 and m.count(OLD_FLAG) == 1
    p.write_text(m.replace(OLD_MAIN, NEW_MAIN).replace(OLD_FLAG, NEW_FLAG), encoding='utf-8')
    out = dst / 'rerank_model_dones'
    ce = CrossEncoder('BAAI/bge-reranker-base', device='cpu', max_length=512)
    ce.model.half()
    ce.save(str(out), safe_serialization=True)
    for junk in out.glob('*.bin'):
        junk.unlink()
    print(f"rerank_model_dones: {sum(f.stat().st_size for f in out.rglob('*') if f.is_file()) / 1e6:.0f} MB")
    test = CrossEncoder(str(out), device='cpu')
    a = test.predict([('what cools the lithium loop', 'The heat exchanger removes heat from the lithium loop.'),
                      ('what cools the lithium loop', 'Mamba is a selective state space model.')])
    print('sanity scores (relevant > irrelevant):', a)
    assert a[0] > a[1]


if __name__ == '__main__':
    main()
