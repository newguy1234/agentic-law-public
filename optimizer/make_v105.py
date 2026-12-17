"""v105 = routed reranker. Questions that name a corpus/library paper (the AI-paper questions) keep the original
MiniLM ms-marco cross-encoder (rerank_model_named/); all other questions (DONES engineering questions) use
BAAI/bge-reranker-base (rerank_model/, from v104).

Why: v104 (bge everywhere) raised DONES context coverage (dev 0.583 -> 0.609) and DONES answers (+4/55, partly noise),
but lowered AI answers (-5/135; SciDQA coverage 0.541 -> 0.516). Routing by the existing named-paper match keeps each
reranker where it measured better. Rank-based use only, so mixing score scales is harmless.

    python optimizer/make_v105.py
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RERANKER = '''

_models = {}
_active = "rerank_model"


def use(name: str) -> None:
    """Select the bundled cross-encoder directory for the following calls ("rerank_model" or "rerank_model_named")."""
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

OLD_SEL = '''    named = _matched_sources(question, corpus, knowledge) if IDENTITY_MATCH else set()
    if named:
        corpus_hits += _identity_restricted_hits('''
NEW_SEL = '''    named = _matched_sources(question, corpus, knowledge) if IDENTITY_MATCH else set()
    try:  # routed reranker: named-paper (AI) questions keep MiniLM, the rest use bge-reranker-base
        import reranker as _rr
        _rr.use("rerank_model_named" if named else "rerank_model")
    except Exception as e:
        print(f"[rag] reranker routing skipped: {e!r}")
    if named:
        corpus_hits += _identity_restricted_hits('''


def main():
    src, dst = ROOT / 'dist/submission_v104_bgererank_candidate', ROOT / 'dist/submission_v105_routedrerank_candidate'
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copytree(ROOT / 'dist/submission_v93_base_candidate/rerank_model', dst / 'rerank_model_named')
    r = dst / 'reranker.py'
    s = r.read_text(encoding='utf-8-sig')
    assert s.count(OLD_RT) == 1
    s = s.replace(OLD_RT, NEW_RT).replace('\n\ndef load_config()', RERANKER + '\n\ndef load_config()', 1)
    r.write_text(s, encoding='utf-8')
    p = dst / 'main.py'
    m = p.read_text(encoding='utf-8-sig')
    assert m.count(OLD_SEL) == 1
    p.write_text(m.replace(OLD_SEL, NEW_SEL), encoding='utf-8')
    # two cross-encoders + embedder exceed the 1e9-byte limit in fp32: store the MiniLM weights in fp16 (upcast on load)
    from safetensors.torch import load_file, save_file
    for w in (dst / 'rerank_model_named/model.safetensors', dst / 'embed_model/model.safetensors'):
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in load_file(str(w)).items()}
        save_file(sd, str(w), metadata={'format': 'pt'})
    subprocess.run([sys.executable, str(ROOT / 'optimizer/finalize_package.py'), str(dst)], check=True)


if __name__ == '__main__':
    main()
