# Setting up this repository on a new machine

IEEE-CIS DSQA competition work (frozen OLMo-3.1-32B, offline RAG over IFMIF-DONES + AI papers).
Current upload queue and live scores: `dist/SUBMISSION_STATUS.md`. History of every change: `results/CHANGE_LEDGER.md`.

## 1. Clone (Git LFS needed for the packaged papers.db / zip)
```
git lfs install
git clone https://github.com/newguy1234/agentic-law.git
```

## 2. Python environments (Python 3.12, Windows tested)
- `.venv`: main environment (packages, evaluation, optimizer scripts).
  `python -m venv .venv` then `.venv\Scripts\pip install -r requirements-lock-venv.txt`
- `.venv-tools`: extra tooling (paper reader, OCR, benchmarks).
  `python -m venv .venv-tools` then `.venv-tools\Scripts\pip install -r requirements-lock-tools.txt`
- `requirements.txt` / `requirements-paper-atlas.txt` are the loose (unpinned) lists.

## 3. Models (not in git)
- OLMo: `allenai/Olmo-3.1-32B-Instruct` from Hugging Face (tokenizer is enough for the search sweep).
- Local generation/judging uses Ollama with the OLMo 32B model; `start_olmo32b_fast.ps1` starts the second server
  on 127.0.0.1:11435.
- Do not start torch on CUDA right after unloading Ollama (crashed the dev PC); evaluation scripts set
  `CUDA_VISIBLE_DEVICES=-1` for retrieval.

## 4. What is NOT in git (rebuildable, see .gitignore)
- `dist/*` packages and zips: rebuild with `optimizer/make_v124.py` (current best candidate) or the other
  `optimizer/make_v*.py` / `optimizer/layer_search.py`, then `optimizer/finalize_package.py`.
- Per-experiment package copies under `results/**` (papers.db, embed_model, rerank_model): duplicates of
  `submission/`.
- `data/candidates/**` databases and the 4.2 GB `data/candidates/v60_breadth/pdfs/` (manifests are tracked).

## 5. Key tools
- `optimizer/package_eval.py --strict`: faithful local A/B of a package (needs Ollama).
- `optimizer/search_sweep.py` + `optimizer/ctx_coverage.py`: generation-free search comparison.
- Eval corpora: `data/eval_corpus/{public_complete,dones_complete,...}`; question sets in
  `results/evaluator_v2_20261014/dev_*.json`.
