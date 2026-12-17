# What worked and what did not — IEEE-CIS Domain QA (IFMIF-DONES + AI papers)

Frozen OLMo-3.1-32B-Instruct, offline, ≤1 GB, ≤1 h on one H100, one upload per day. Score = domain-balanced binary
LLM-judge accuracy (DONES and AI weighted equally; ~15 DONES + ~35 AI questions on the live half), inference time breaks
ties. Written 16 Oct 2026.

## Leaderboard history

| Package | Score | Inference | What it was |
|---|---|---|---|
| baseline_run1prompt | 51.43 | | first prompt |
| deep_candidate_v2 | 47.14 | | multi-step/tool-calling answers (worse) |
| v53_source | 53.81 | | source-labelled context |
| v51_fill_window | 55.24 | | larger context fill |
| **v57 lean consolidated** | **57.14** | ~2,500 s | hybrid search + cross-encoder rerank, ~9k-token context, one direct answer call |
| v62 named papers | 57.14 | | papers named in the question retrieved first (no change) |
| v66 title fix | 55.4 | | small-caps title fix + matcher (−1.7, within noise) |
| **v73 figures** | **60.48** | 2,580.8 s | v71 (premise note, typo fix, routed library) + verified figure notes + model-free figure passages |
| **v84 all positive** | **60.48** | **1,991.2 s** | short-answer GA prompt + context compression + library papers + retrieval settings: same accuracy, 23% faster |

Organisers' simple RAG baseline: 57.14. Second place: 68.57 at 652 s (very short answers).

## What worked

| Method | Evidence |
|---|---|
| **Lean single-call answering** (retrieve → one answer) | v57 57.14 vs deep tool-calling 47.14 |
| **Verified figure notes** (`optimizer/figure_atlas.py`, `data/figure_notes/notes.json`, 118 notes) | Part of v73 (+3.3). Overnight search: turning them off cost 0.017 DONES coverage and 0.07–0.10 on figure questions; figure-only questions 0/4 → 4/4 |
| **Model-free figure passages for every PDF** (`figure_index.py`) | In v73 (+3.3 on the leaderboard) although local tests showed −2/40 on QASA: local AI tests did not predict the hidden result |
| **Premise note** (`premise.py`) | Fixes false-premise questions (sample_07 "on-line nitrogen trap") |
| **Short-answer prompt found by a prompt GA with a length penalty** (`optimizer/prompt_ga.py`) | 25 public samples 0.85 = v76 0.85 at 164 vs 371 tokens; 40 QASA 0.80 = 0.80 at 200 vs 358 tokens; strict grading 0.58 (v71 0.56). Literature agrees (CAPO cost-aware prompt optimisation, Concise Thoughts, Token-Budget-Aware reasoning) |
| **Extractive context compression**: lossless repeated-sentence removal keeping headers + reranker pruning of the 30% least relevant passages | No accuracy loss in the GA/QASA tests, context ~10.1k → ~7.0k tokens. Literature: extractive pruning beats token deletion (Characterizing Prompt Compression 2024, Provence, Adaptive-k) |
| **Strict grading by Claude as the calibrated evaluator** | v71 strict 0.56 vs leaderboard 57; the local OLMo binary judge said 0.76–0.83 |
| **Bundling public DONES papers into the library** | v84 retrieves sample_08's answer (ICS 2.015 l/s ≈ 2%) even when the corpus lacks the paper |
| **Budget-neutral retrieval settings from the overnight GA** (table probe 8, 80 candidates, 5 neighbour anchors, 4 library passages) | Coverage +0.012 at the same 9k budget, mostly numeric/exponent questions (in v84, not yet answer-tested) |
| **Typo correction for retrieval only** | 114/143 injected typos restored, 0 false corrections (harmless) |

## What did not work

| Method | Result |
|---|---|
| First "concise" prompt (answer + supporting fact) | Local 2 better / 19 worse; strict 0.40 — short but wrong values; length was not the problem, the format was |
| Requirement checklist in the prompt, per-requirement retrieval, evidence-first answering, few-shot style examples | All neutral to negative (evidence-first 0.53 strict, few-shot 0.47) |
| Self-verification pass (model checks its own answer) | Kept 24/25 drafts incl. all wrong ones (Huang et al. 2024: no self-correction without feedback) |
| Larger context budgets (16k) | 7 better / 10 worse; coverage rises with budget but answers do not |
| Library searched for every question (v67) | Harmful; routed to facility questions only (v68+) |
| Clusters, citation graphs, BGE reranker, Docling extraction | Coverage within ±0.02; Docling slower and worse |
| Lossless compaction that merges passages under one header (v79) | 2 better / 6 worse: per-passage headers matter |
| Exponent/subscript restoration (`math_text.py`) | Coverage +0.002 (neutral); shifts chunk boundaries |
| Further prompt-GA generations | Small prompt tweaks moved accuracy by up to 0.14 — beyond what 70 questions + a noisy judge can resolve |
| Synthetic DONES dev questions as a target | Generated from our own library; include off-target topics (F4E finance, ITER, IsoDAR); select on the 25 public samples + QASA instead |
| LoRA, vision models | Not done: LoRA needs the 64 GB weights; vision models cannot run on the server |

## Lessons for evaluation

- Identical reruns flip ~6 of 110 answers: treat differences below that as noise.
- The local OLMo judge is lenient and rewards long answers; strict grading on the public samples tracks the leaderboard.
- What moved the hidden score was content the model could not see before (figures); retrieval and prompt tweaks did not.
- Answer length dominates inference time; context length matters little (prefill is cheap on an H100).

## Infrastructure notes

- Build contexts on CPU (`CUDA_VISIBLE_DEVICES=''`); torch CUDA right after unloading Ollama crashed the PC once.
- Evaluation tools use a second Ollama server on `127.0.0.1:11435` (`start_olmo32b_fast.ps1`, 2 parallel, q8_0 KV cache); killing all Ollama processes takes it down.
- Packages may only use server-installed libraries; PyMuPDF, rapidfuzz, sentence-transformers and the bundled models are available.

## Connecting the dots

1. **The hidden score moved only when the model got content it could not see before.** Retrieval sophistication added
   nothing (our v57 = the organisers' simple RAG baseline = 57.14; named papers, routing, budgets, rerankers: no gain).
   The one jump (+3.3, v73) came from figures — information that text extraction loses. The bottleneck is not *finding*
   the passage but the passage *containing* the fact in a readable form.
2. **Our optimisers optimised proxies that disagree with the judge.** Context coverage rewards more text; the local
   OLMo judge rewards long answers and is lenient (0.83 local vs 0.57 hidden); the synthetic DONES set rewards
   hyper-specific recall of off-target documents. Every time a proxy said "better", the leaderboard said "same". The
   proxies that tracked the leaderboard were strict grading of the public samples and the figure-question checks.
3. **Answer form is a lever we neglected until second place showed it** (68.57 at 652 s, short answers). References
   are "deliberately concise"; a concise, correct answer gives a strict judge less to object to. v82/v84 test this.
4. **The remaining errors are reasoning, not retrieval.** On the public samples, 7 of the ~11 strict failures have the
   right paper in context (samples 11, 12, 13, 16, 17, 21, 23 — all AI). AI is ~35 of 50 live questions.
5. **Two wins can quietly interact.** In v82/v84 the repeated-sentence removal treated the label
   `[Figure description: Fig.` as a duplicate sentence (the splitter breaks at "Fig. ") and stripped it from every note
   after the first. The note text survived, but the model lost the marker saying the passage is a verified figure
   description. Fixed in v85: bracketed labels are never deduplicated and figure notes are never pruned (all notes
   kept on the 4 figure questions, contexts still ~33% shorter). An earlier claim here that pruning dropped the notes
   was wrong: the counts measured the marker, not the content.

## Gaps (ranked by expected leaderboard value)

| Gap | Why it matters | Next step |
|---|---|---|
| Dedup stripped figure-note labels | Notes looked like anonymous text in v82/v84 | Fixed in v85 (labels kept, notes never pruned); preflight passed |
| AI reasoning errors with the right paper in context | ~7 of 15 AI samples wrong; AI is 70% of live questions | Spend the time saved by short answers: a second short pass that extracts the key claim from the named paper's evidence before answering, or answer selection among 2–3 short drafts (universal self-consistency) |
| Only 118 of ~620 DONES figures described | Figures are where hidden DONES facts live | Continue verified notes, prioritising IFMIF-DONES papers |
| Tables: never audited | DONES values sit in tables; `find_tables` misses borderless tables, cap 60/doc | Audit numbers in tables vs indexed chunks; layout-based fallback |
| Calculation questions | sample_09-type: values present, product never computed | Deterministic arithmetic hook, or the "derive" instruction tested on calculation questions only |
| Evaluation set too small and partly off-target | 25 real samples; ±1 question = ±0.07 | Write ~30 organiser-style questions from the DONES PDFs, strict-grade them |
| Unknown server time breakdown | Cannot tell how much of 2,580 s is indexing vs generation | Log per-stage timings in the package output |
| Phase 2 (40% innovation) write-up | The GA, prompt GA with length penalty, verified figure atlas and calibrated evaluator are the story | Draft the 4-page IEEE paper from this document |

## What the literature says about each gap

| Gap | Literature | What it implies for us |
|---|---|---|
| Reasoning errors with the right paper in context | Lost in the Middle (Liu et al. 2023, arXiv 2307.03172); Found in the Middle (2406.16008); Attention Basin (2508.05128): attention concentrates at the edges of the context | Already tested: edge vs source ordering (v53 source). Not yet tested: putting the named paper's passages *last*, next to the question; cheap and budget-neutral |
| | Refiner (2406.11357), LongRefiner (ACL 2025): a separate extraction pass cuts tokens ~80% and raises multi-hop accuracy | Our in-answer "quote then answer" failed (0.53 strict). A *separate* short extraction call is different and untested, but doubles calls; try only on AI questions with a named paper |
| | Universal Self-Consistency (Chen et al. 2023, 2311.17311); Latent Self-Consistency (2508.18395); Atomic SC (2405.13131) | Short answers make 3 samples affordable (~200 tokens each). For short answers voting/selection beats single sampling; USC costs one extra selection call. Best candidate use of the time saved |
| | Huang et al. 2024 (no self-correction without feedback) | Confirms our failed self-verification; don't retry |
| Judge behaviour | Zheng et al. 2023 (verbosity bias); 2510.12462: a strict-rubric judge is largely immune to verbosity, but punished factual errors hard | Matches our data: the hidden judge is strict, so extra sentences risk a wrong claim more than they earn credit. Supports short answers |
| Tables | DocLayNet tool comparison (2025): Table Transformer best on scientific tables, PyMuPDF best on text; Camelot docs: PyMuPDF table finding is geometry-only and weak on borderless tables | **Audited 16 Oct:** across 225 public PDFs, 556 of 1,231 table captions (45%) sit on pages where `find_tables()` finds nothing; 186 of them in non-arXiv (mostly DONES) papers. `strategy="text"` "finds" a table on 555/556 pages: unusable as a detector, as the literature warns. The values survive in plain text but one cell per line (DONES neutronics Table 1: "Beam Loss Monitors / 0.005 / 0.104 …"), so row–column links are lost. Next: rebuild rows for captioned pages without a detected table by grouping `get_text("words")` on the same baseline (model-free, no new dependency) |
| Calculations | Program of Thoughts (2211.12588): offloading arithmetic to an interpreter, ~12% over CoT on numeric/table QA | A restricted Python-expression evaluator in the package (no new dependency) for questions with "calculate/estimate/how many" |
| Small evaluation set | tinyBenchmarks (2402.14992): IRT-selected anchor items estimate full accuracy within ~2% | Our 25 samples + noise of ~6/110 cannot resolve <0.07 differences; weight anchor items, or grow the strict set with organiser-style questions |

## Reading the answers (16 Oct, not judge scores)

Answers of v71 (long), the GA prompt (v82/v84), and the 150/100/50-word variants were read side by side on the
public samples, and v84 vs v88 on SPIQA test-B and SciDQA (`optimizer/side_by_side.py`, `optimizer/bench_read.py`).

**Shortening did not change content**: v84 and v88 answers are near word-for-word the same claims; the shorter
prompt removed padding. Several v84/v88 verdict differences on SciDQA are judge noise on near-identical text, and
some "wrong" verdicts are judge errors (SciDQA 280 gives the exact 7,857/400/400 split).

**What wrong answers lack** — they are fluent summaries of the context that answer a neighbouring question:

| Pattern | Examples | What the reference has instead |
|---|---|---|
| Generic or "results" reason for a why-question | sample 11 (codebook utilisation), 17, 21 (textbook Bayesian vs frequentist, even "continuous outputs"), SciDQA 464, 1384 | the paper's own argument: "hierarchical clustering collapse", "zero covering ⇒ unique fixed point", "binary success/failure ⇒ Bernoulli" |
| Circular restatement | sample 13 ("Y is lush because Theorem 4.1 says so"), SciDQA 2331 ("not TAPE because they use SCOPe") | the proof step / the actual reason (8 classes harder; same as ESM-1b) |
| Wrong answer type | SPIQA 2204 (definition instead of the hepatitis example), SciDQA 17 (a value instead of how the bound is obtained), sample 01 (recombination, a sub-step, instead of energy deposition) | the example / the method / the fundamental process |
| Reviewer framing accepted or claim re-asserted | sample 12 (Yes/No flips across prompts), SciDQA 467 ("architecture is novel" instead of the controlled ablation) | the authors' evidence: ablation at comparable parameters, design reasons |
| Borrowed from another paper | sample 16 ("Euclidean-norm normalisation" from another FCM paper in context), sample 23 (α as a worker count; w50 answers about Byrd-NAFL) | the named paper's mechanism (state-space shrinking; α is an angle) |
| Incomplete lists | SPIQA focal loss (misses hinge, Huber) | every item |
| Missing decisive numbers | SPIQA YOLO k=5 (no 61.0 vs 60.9 IOU) | the numbers that settle the claim |
| Source absent | samples 05, 18, 21 | — |

SciDQA: in 15 of 27 wrong answers the named paper contains the reference's facts but the context does not
(retrieval within the right paper); SPIQA wrong answers are all usage (facts in context).

**Next functionality tested from this**: `optimizer/answer_intent.py` adds one rule-chosen line per question
(why / example / how-obtained / list / challenge) and names the target document when the question names a paper;
no extra model call (`optimizer/intent_probe.py`).

**Intent guidance result** (`results/intent_probe/changed.md`, 185 questions): routed judge 125 → 129 (8 up, 4 down,
noise-level), tokens slightly lower. Read pair by pair:
- real gains, mostly from the target-document line: sample 11 now gives the authors' mechanism (balanced k-means on
  the last layer; RQ-VAE loses distinctive features), sample 20 quotes the paper, SPIQA batch-size → "grid search",
  intra-class variability → "multiple objects at various scales"; sample 23 says the definition is not in context
  instead of describing another paper; sample 16 drops part of the borrowed mechanism;
- one real regression from a rule misfire: SciDQA 2326, a reviewer critique containing "examples", got the example
  line and listed datasets → the example rule now needs an explicit request, and reviewer phrasing ("I feel", "to what
  extent", "not comparable", "it would be helpful") counts as a challenge;
- sample 12 (challenge) stopped accepting the "unfair" framing but was cut at 160 tokens before its verdict, which
  motivated the per-question budget;
- several judge flips are noise on near-identical text; one judge error (ShuffleNet: base 8.75 MFLOPs marked correct
  against a reference of 13).
Unfixable by instructions: sample 13 (proof step not in context), 21 and 18 (source absent).

**Per-question length budget** (`answer_intent.length_budget`): 100 words / 160 tokens for a plain question, plus
+45 words per extra asked part, +40 for a calculation, +30 for a figure/table to read, +60 for a list, +25 for an
explanation, at most 250 words; tokens ≈ 1.6 × words. Reference answers of multi-part/list questions are 3–5×
longer (median 200–250 words vs 44). Being tested (`optimizer/length_adapt_probe.py`).

## Computer vision for raster figures (16–17 Oct)

Measured on 18 facility PDFs: 564 figures, 197 raster; only 5 raster figures have their numbers as real text and
10 have their part labels as text — so without OCR, raster figures are opaque to the pipeline (no OCR package or
model is installed on the server).

Built a model-free-labelled OCR instead of using an LLM: `optimizer/ocr_data.py` renders the corpus PDFs and labels
each word crop with the PDF's own text layer (90k crops, degraded to look like figure labels: low resolution, blur,
JPEG, grey/inverted backgrounds); `optimizer/ocr_synth.py` adds 40k synthetic tick labels (scientific notation,
"10"+superscript); `optimizer/ocr_train.py` trains a 1.5M-parameter CRNN+CTC (≈6 MB, PyTorch only). Held-out PDFs:
character error 0.064 after 6 epochs. `optimizer/figure_ocr.py`: classical text detection (local-contrast
binarisation, connected components, baseline grouping) + the CRNN.

`optimizer/figure_colormap.py` decodes colour maps: finds the colour bar (narrow, uniform across, many colours
along, background on both sides), reads its ticks (superscript powers, ×10^k multipliers, merged "101/102" powers),
fits a linear/log scale robustly (pairwise hypotheses, aligned tick column, even spacing), maps the map's pixels
through the bar colours. Checked against the paper's text on DONES neutronics Fig. 41: fast flux max ≈ 3.1e14 at the
beam spot (text: up to 4.4e14), thermal median 3.9e10 / max 4.6e10 (text: 3.7e10 front, up to 5.4e10). Survey of
483 raster images: 33 decoded; correct on Figs 18, 30, 41 and the log-labelled ITER maps; the scientific-notation
tick labels ("1.00E+03") were misread before the synthetic-tick fine-tune → acceptance now requires evenly spaced,
regularly stepped ticks.

## Speed (target: second place's ~641 s)

Where v84's 1,991 s goes (estimated from the v73→v84 drop and a CPU profile, `optimizer/profile_run.py`):

| Stage | Estimate | Evidence | Fix |
|---|---|---|---|
| PDF parsing | ~600 s | 640 s CPU for 225 PDFs, **90% in `find_tables()`** (`profile_indexing.py`) | v87: `find_tables` only on pages that mention a table (495 → 183 s; the 614 tables dropped are mostly figure-internal text the figure passages already cover) + parsing in parallel worker processes (fork, 15-min timeout, sequential fallback) |
| Generation | ~1,000 s | shortening answers by ~200 tokens saved 590 s → ~18–36 tok/s | v88: "under 100 words" + 160-token cap: 196 → 131 tokens with no loss (routed judge, 65 questions; word limits below 100 are ignored by the model, a 120 cap loses answers). Prompt-lookup decoding (LLMA; `prompt_lookup_num_tokens=10`, built into transformers): replaying 70 real answers needs 8,084 forward passes for 11,376 tokens (≤1.41×). Identical to greedy except at near-ties (a 0.008 logit gap flipped one token on a random tiny model). Shorter answers: `length_probe.py` |
| Retrieval per question | ~3 s × 105 on CPU | cProfile: 2.3 of 3.1 s was query expansion re-stitching whole documents per acronym sense check | v87: cache each document's text once (contexts identical on 25/25) |
| Term mining | ~60 s | CPU profile | v87: fork pool (identical output) |
| Model load | ~100–150 s | — | fixed cost |

Checked and fine: OLMo's config sets `use_cache=False`, but `from_pretrained` + `generate()` still keeps a KV cache (verified on a tiny model with the real config files).

## Judge calibration (16 Oct)

The local binary judge agreed with Claude's strict grades on DONES (19/20) but passed 12 of 15 wrong AI answers:
it accepts any plausible reason. A key-point rubric (state the reference's paper-specific point, then check it)
agrees 26/30 on AI but worse on DONES (15/20). Routed by domain (`binary_judge.grade_routed`): 45/50 agreement vs
36/50. Literature agrees that the reference answer is the main lever for judge agreement (No Free Labels,
arXiv 2503.05061).

## Benchmarks worth adding (download needs approval)

| Benchmark | Why | Size |
|---|---|---|
| PeerQA (2025) | questions from peer reviewers, answers by the papers' authors — closest to the organisers' AI questions | 579 QA / 208 papers |
| SciDQA (2024) | reviewer–author OpenReview Q&A, expert-edited, deep-reading questions | ~2.9k QA |
| SPIQA test-A/B (NeurIPS 2024) | human-written figure/table questions on CS papers (from QASA/QASPER) | ~hundreds |
| NuclearQA (2023) | 100 expert nuclear-domain questions; nearest public set to DONES | 100 |

No public fusion-engineering QA benchmark exists; DONES evaluation must stay on the public samples plus questions
written from the DONES PDFs.

## Current packages

- `dist/submission_v88_fast_w100_candidate.zip` — v87 + under-100-words prompt + 160-token cap + 135 figure notes; recommended next upload (preflight passed, sha256 96e7e8a4…).
- `dist/submission_v87_fast_candidate.zip` — v85 + speed changes (table gating, parallel parsing/mining, sense-check cache, prompt lookup) (preflight passed, sha256 c1a63d36…).
- `dist/submission_v85_notes_protected_candidate.zip` — v84 + figure-note labels kept and notes never pruned (sha256 2343b0be…).
- `dist/submission_v84_all_positive_candidate.zip` — scored 60.48 at 1,991 s.
- `dist/submission_v82_short_answers_candidate.zip` — short answers + compression only (fully tested).
- `dist/submission_v76_v73_more_notes_candidate.zip` — v73 code + 118 notes (fallback).
- `dist/submission_v73_figures_candidate.zip` — best scored so far (60.48).
