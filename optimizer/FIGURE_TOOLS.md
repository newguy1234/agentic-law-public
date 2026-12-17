# Figure tools

Tools that give the text-only answer model access to what PDF figures show, without loading any extra model.

| File | Role | Runs |
|---|---|---|
| `figure_index.py` | One passage per figure for any PDF: caption, text printed in the figure, the paper's sentences citing it, decoded plot values. | In the submission, at indexing time, on unseen corpora. About 0.16 s per PDF. |
| `figure_data.py` | Decodes vector line plots: axis fitting (linear/log), series by colour, legend names, sampled values, maxima/minima, crossings. | Called by `figure_index.py` for figures with axis numbers. |
| `figure_atlas.py` | Offline: render pages, keep hand-written figure notes in `data/figure_notes/notes.json`, verify every note against its paper (`check`), export verified notes to a package (`export`). | Development only. |
| `kb.py`, `failure_map.py` | Technique knowledge base (ATLAS literature) and failure classification of graded answers. | Development only. |

Verification rules for notes (`figure_atlas.py check`): the caption must be in the paper; every number in a
description must be in the paper text or a recorded reading; a reading must not conflict with a value the text
states for the same quantity (unless the value is printed on the figure's page); readings must agree with the
decoded curve where one exists. Failing readings are removed rather than shipped.

Typical use:

    python optimizer/figure_index.py <pdf> --plots          # see the passages for a PDF
    python optimizer/figure_atlas.py render <pdf> --pages 8   # page images to describe
    python optimizer/figure_atlas.py check                    # verify notes
    python optimizer/figure_atlas.py export dist/<package>    # ship verified notes
