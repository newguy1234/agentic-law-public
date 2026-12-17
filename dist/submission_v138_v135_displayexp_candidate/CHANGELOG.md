# v138 change log

v138 = v135 + display-only exponents (`exponent_table.py`, three small edits in `main.py`).

## 2026-11-02: v138

- Search and ranking stay on plain text. The final context gets raised exponents back ("1018" -> "10^18"), only between
  the same two neighbouring words as on the PDF page where the word carries an exponent.
- Worker processes build the table beside indexing, with their own 600 s deadline. If the table is late or fails, the
  context stays plain as in v135.

# v135 change log

v135 = v134 with two settings changed (only `main.py` differs):

## 2026-11-01 00:40: v135

- `ROUTED_STOP`: questions outside the facility domain (`_LIBRARY_DOMAIN` does not match, i.e. AI-paper questions)
  get v133's sentence "Stop as soon as the question is answered: no background it did not ask for, no restating of
  the context, no closing summary." before "Keep the answer under 150 words." Facility (DONES) questions keep v114's
  prompt. v133 (sentence for every question): SciDQA60 0.567 -> 0.700, SPIQA60 0.867 -> 0.883, samples AI +1, but
  DONES dev 0.733 -> 0.689. Routing: 2 of 135 AI dev questions match the domain regex; 41 of 55 DONES questions match.
- `MATH_TEXT = False`: retrieval stays byte-identical to v114 until the exponent-keeping text is scored.

# v134 change log

Base: `submission_v114_stopwords_candidate` (v114). Every change is a flag in `main.py`; setting the flags back
(`CALC_PROMPT`, `SCIARITH_CHECK`, `MATH_TEXT`, `LOAD_MODEL_IN_BACKGROUND` = False, `ARITH_CHECK` = True,
`PARSE_WORKERS` = 1) gives v114's behaviour.

## 2026-11-01: arithmetic improvements

- **Answer checker: sciarith only (`ARITH_CHECK = False`).** v114's `arith_check.py` broke correct answers: on
  `31.7 + 18.41 * 0.25 = 31.7 + 4.60` and `81.1 + 8.7 * 20 = 81.1 + 174` it ignored the `31.7 +` / `81.1 +` before the
  product, "corrected" the first value after `=`, and then replaced every later copy of that value in the answer.
  Over 326 saved answers with arithmetic, sciarith alone makes every correct fix arith_check made, and none of the
  wrong ones.
- **Checker: plain words are not variables** (`sciarith/checker.py`, `_WORDS`). `is 125 mA = 1.25 × 10^-4 A` was
  skipped as if "is" multiplied the number; now corrected to `1.25 × 10^-1 A`. `q is 2 x 3 = 6` is still left alone.
- **Exponents kept when reading papers (`MATH_TEXT`).** PDF text is read with `sciarith/pdf_text.py`: a raised,
  smaller span after `10` or a unit is written as `^x`, so the model sees `10^18 n/m^2/s`, `cm^2/s`, `1.04×10^-6`
  instead of PyMuPDF's `1018 n/m2/s`. 21 IFMIF-DONES PDFs (1,063 pages): 1,391 exponents restored, other text
  unchanged, 2.0 s → 2.1 s.
- **Exponents kept in figure text.** The text printed inside a figure (`figure_index.py`, `_region_text`) is read the
  same way (`page_text(..., clip=region)`); figure-citing sentences come from the same page text. Vector-plot tick
  labels already kept powers of ten (`figure_data._merge_powers`).
- **Isotopes are not exponents** (`sciarith/pdf_text.py`, `_ISOTOPE`): a raised mass number before an element
  symbol stays as written (`7Li(p,n)7Be`, not `^7Be`).
- **Figure notes audited:** `sciarith.check` finds no arithmetic error in the 224 notes of `figure_notes.json`.

Tests: sciarith's 81 cases pass; stress test (20,000 random formulas × 3 answers) 0 false changes, 0 wrong
values, recall 98.0% (unchanged); 8 new cases for the patterns above pass; parallel parsing with exponents kept
equals sequential parsing on 12 DONES PDFs.

## 2026-10-31: v134 created (commit d782efd7)

- `CALC_PROMPT`: calculation questions (`sciarith.is_calculation`, 7–12% of dev questions) get sciarith's
  instructions appended to the system prompt: SI units first, each step written as `expression = result`, final
  value with its unit last.
- `SCIARITH_CHECK`: `sciarith.check` recomputes every written step of the answer (divisions, powers, powers of ten,
  LaTeX, unit conversions) and rewrites wrong results in the answer's own notation. `sciarith/` is the vendored
  sciarith 0.1.0 (checker, prompts, pdf_text; standard library + PyMuPDF only).
- `PARSE_WORKERS = 8`: corpus files are parsed in subprocess workers (`corpus_files.py`; no fork, no re-import of
  the caller's `__main__`). Unfinished files fall back to sequential parsing. 40 PDFs: identical output,
  130 s → 40 s.
- `LOAD_MODEL_IN_BACKGROUND`: the LLM loads in a thread while the corpus is indexed on the first question.

Not yet scored with the 32B model.
