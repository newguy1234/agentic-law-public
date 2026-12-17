Entry point: `main.py` -> `answer(question, corpus_dir, model_id) -> str`. Runs offline.

Figure handling (no extra model; PyMuPDF only):
- `figure_index.py`: for every PDF in `corpus_dir`, one passage per figure built from the document itself:
  caption, text printed inside the figure, the paper's sentences citing it, and for vector line plots the decoded
  series values, maxima/minima and crossings (`figure_data.py`, only for figures with axis numbers, time-capped).
- `figure_notes.json`: pre-written figure descriptions for known IFMIF-DONES papers, each verified against its paper;
  attached when a corpus file matches by name, title or caption.
Flags in `main.py`: FIGURE_PASSAGES, FIGURE_PASSAGE_PLOTS, FIGURE_NOTES, FIGURE_DATA (off).

v134 = v114 (stopwords) + these changes, each a flag in `main.py` (details and test results: CHANGELOG.md):
- `CALC_PROMPT`: calculation questions (`sciarith.is_calculation`) get sciarith's instructions appended to the system
  prompt: SI units first, each step written as `expression = result`, final value with its unit last.
- `SCIARITH_CHECK`: `sciarith.check` recomputes every written step (divisions, powers, powers of ten, LaTeX, unit
  conversions) and rewrites wrong results in the answer's own notation; v114's `arith_check` is off (`ARITH_CHECK`).
  `sciarith/` is the vendored sciarith 0.1.0 (checker, prompts, pdf_text).
- `MATH_TEXT`: paper text and text inside figures keep their exponents (`10^18 n/m^2/s`, not `1018 n/m2/s`).
- `PARSE_WORKERS` / `LOAD_MODEL_IN_BACKGROUND`: corpus files are parsed in subprocess workers (`corpus_files.py`,
  no fork, results identical to sequential parsing), and the LLM loads in a background thread while the corpus is
  indexed. Anything a worker does not finish is parsed sequentially.
