Entry point: `main.py` -> `answer(question, corpus_dir, model_id) -> str`. Runs offline.

Figure handling (no extra model; PyMuPDF only):
- `figure_index.py`: for every PDF in `corpus_dir`, one passage per figure built from the document itself:
  caption, text printed inside the figure, the paper's sentences citing it, and for vector line plots the decoded
  series values, maxima/minima and crossings (`figure_data.py`, only for figures with axis numbers, time-capped).
- `figure_notes.json`: pre-written figure descriptions for known IFMIF-DONES papers, each verified against its paper;
  attached when a corpus file matches by name, title or caption.
Flags in `main.py`: FIGURE_PASSAGES, FIGURE_PASSAGE_PLOTS, FIGURE_NOTES, FIGURE_DATA (off).
