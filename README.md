# Domain QA over IFMIF-DONES and AI papers (IEEE-CIS Domain QA entry)

Code from our entry to the IEEE-CIS Domain QA challenge: answering questions about the IFMIF-DONES fusion-materials
facility and about AI research papers with a frozen OLMo-3.1-32B-Instruct model, offline, under a 1 GB package and a
1-hour limit on one H100. The score is a domain-balanced LLM-judge accuracy.

The approach is retrieval, then one direct answer call: hybrid search with a cross-encoder reranker, verified figure
notes and model-free figure passages, a premise check for false-premise questions, extractive context compression, and
a short-answer prompt found by a prompt search with a length penalty. Our best live score was 69.52 (organisers'
baseline: 57.14).

| Read first | What it covers |
|---|---|
| `METHODS_WHAT_WORKED.md` | What worked and what did not, with the leaderboard history |
| `DESIGN.md`, `SETUP.md` | Design and setup |
| `RESEARCH_REPORT_2026-10-11.md` | The research report |
| `paper/` | Method write-ups (LaTeX) |
| `submission/`, `dist/` | The submission package and later candidates |
| `optimizer/` | Prompt and retrieval search, evaluation |
| `kaggle/` | Evaluation scripts that ran on Kaggle |

**Not included:** the competition data, the paper corpora and PDFs, the benchmark datasets (SciDQA, QASA and others),
OCR arrays and model weights (a 384-dimension sentence-transformers embedder and a cross-encoder reranker). They
are third-party material or too large. Paths in scripts are those of the original machine.
