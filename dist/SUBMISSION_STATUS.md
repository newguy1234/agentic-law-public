# 2 Nov 01:50 — LIVE TEST: v139 (`dist/SUBMIT_NEXT_v139_quotefirst.zip`, sha256 bf0c006b…)

v139 = v138 + quote then answer for facility questions only. Uploaded as a live test; no local score yet, and v139 was never
run with the real model. Best live stays v135 (69.52) until something beats it. v138 alone is the safer upload.

# 2 Nov 01:45 — NEXT UPLOAD: v138 (`dist/SUBMIT_NEXT_v138_display_exponents.zip`, sha256 7803ef05…)

v138 = v135 (best live, 69.52) + display-only exponents: retrieval unchanged, final context shows 10^18 instead of 1018
where the neighbouring words match the PDF page. Local exact A/B vs v135: 146 vs 144 of 190 (+3/-1, p 0.625), so no loss
but no established gain; a live probe. If it scores below 69.52 by more than one question, v135 stays best.

# 1 Nov 01:15 — NEXT UPLOAD: v135 (`dist/SUBMIT_NEXT_v135_routedstop.zip`, sha256 c923eecec147…)

v135 = v114 + sciarith (calculation prompt for calculation questions, sciarith answer check; v114's arith_check off)
+ v133's "Stop as soon as the question is answered" sentence for AI-paper questions only (facility-domain regex
routes DONES questions to v114's prompt). Retrieval identical to v114 (MATH_TEXT off). Local A/B vs v114:
DONES dev 0.733 -> 0.778, samples DONES 0.700 = / AI 0.467 -> 0.533, SciDQA60 0.567 -> 0.683, SPIQA60 0.867 -> 0.883.
Net +11/190. Not scored: MATH_TEXT (exponents kept in paper/figure text, contexts in ctx_v134) and v136 (extra
AI-only "authors' own reason / reported value" sentence; scoring left running, results/package_eval/v136_run.txt).

# 31 Oct 07:30 — NEXT UPLOAD: v133 (`dist/SUBMIT_NEXT_v133_v114_norambling.zip`, sha256 b2ab0c3a…)

v133 = v114 (best live, 68.10) + one prompt sentence: "Stop as soon as the question is answered: no background it did not
ask for, no restating of the context, no closing summary." Only system_prompt.txt differs. Exact local A/B vs v114:
AI dev (scidqa60) 0.567 -> 0.700 (+11/−3), samples AI +1 net, samples DONES =, DONES dev −2 net (known flipper questions).
Net +7/130; answers 10–18% shorter. SPIQA60: 0.867 -> 0.883 (+3/−2). Total +8 over 190 dev questions.

# 31 Oct 07:20 — NEXT UPLOAD: re-upload v114 (`dist/submission_v114_stopwords_candidate.zip`); v132 rejected

v132 (template query stopwords) lost 3/45 on DONES dev in the exact answer A/B (0.733 -> 0.667, 0 gains; samples equal).
Context pruning 45% (−3 DONES dev) and 15% (net 0 over 70) also rejected. Nothing tested since 30 Oct beats v114 locally.
Re-uploading v114 measures live run-to-run noise (v106 and v114 share settings yet scored 65.24 vs 68.10).

# 31 Oct — v129 scored 66.19 live (v114 68.10 remains best)

The 394-note build gave −4/210 (about −1 DONES, +1 AI) versus v114: notes are not the lever for a jump.
Candidate: `dist/submission_v132_template_stopwords_candidate.zip` (efaa2b71…) = v114 + question-template words
("in the context of", specific, regarding, according, ...) removed from BM25 query tokens; only paperdb.py differs.
Local coverage near-neutral (samples +0.004, DONES dev −0.001, AI =); few contexts change. Low-risk probe.

# 30 Oct afternoon — still NEXT UPLOAD: v129 (now 394 notes, sha256 f4da0358…)

Since the morning build: +33 notes for 13 DONES sources that the hidden corpus holds as text
(data/eval_corpus/*/dones_sources/*.txt; open-access PDFs downloaded, every caption verified to occur in the .txt):
177Lu production, diagnostics overview, TC-liner FEM, FAFNIR (target + risk-reduction), LIPAc re-buncher fabrication and
high-power tests, CAS space-charge chapter (IFMIF LEBT compensation), MuVacAS DRL pressure control, Bessel-PID tritium
control, IFMIF neutronics thesis, DEMO scoping, LiLiT, W photon source, FNO beam profiles, LIPAc repeller emittance.
Collision check: each note attaches only to its own source (pdf + txt copies).

Optional speed build: `dist/submission_v130_tables_candidate.zip` (e4822ffa…) = v129 (394 notes) + find_tables skipped on pages
with no vector drawings. Tables byte-identical on 448/448 local PDFs; table time -13%. Rebuild with make_v130.py after
v129 changes. Answers identical by construction; live runtime noise (~±500 s) will hide the gain.

v131 (no-rambling prompt sentence, optimizer/make_v131.py): samples DONES 0.7 -> 0.8, AI =; DONES dev 0.778 -> 0.711
(−3, mostly judge noise on near-identical answers; one real loss: dropped the correct "60 K" alternative); tokens −10–20%.
AI dev pending. Not recommended unless AI dev is clearly positive.

# 30 Oct morning — NEXT UPLOAD: v129 (v121 scored 65.24; v114 68.10 remains best)

**`SUBMIT_NEXT_v129_v114_notes.zip`** (f4da0358…) = v114 (best live) with only figure_notes.json changed: 394 verified
figure notes (116 new: 48 for seven 2025 NF IFMIF-DONES special-issue papers, 34 for eighteen more DONES/LIPAc papers (EUROfusion FP8 overview, surrogate models, design evolution 2021, engineering design 2018, IFMIF/EVEDA achievements 2026, safety 2019, concrete shielding benchmarks, transmutation, test-cell neutronics, HFTM neutronics, nuclear data libraries, W/Cu irradiation, SPND signals, complementary experiments hall, beam diagnostics, Li target system, LIPAc commissioning), 34 for un-noted data figures of public
DONES sources). Exact local A/B vs v114 on own contexts: samples DONES 0.7 = 0.7, AI 0.467 = 0.467 (3 answers changed,
same verdicts); DONES dev 0.733 -> 0.778 (+2, 0 losses; the 2 flips are context-shift noise, not figure facts). Adds figure-only facts.
Do not upload v121-v128 (answer-side notes lost ~2 AI questions live; PRF lost ~12 points).

# 30 Oct night — v121 uploaded (score pending). Next: v128.

1. (uploaded 30 Oct) `SUBMIT_THIS_v121_intents.zip` (f5cb6693…).
2. **`SUBMIT_NEXT_v128_lean_notes.zip`** (fe8a31c0…) = v121 + pruned library + table speed-ups (v125) + 48 new
   verified figure notes for seven 2025 Nuclear Fusion IFMIF-DONES special-issue papers (safety/licensing, test
   systems, irradiation modules, breeding-blanket mock-ups, accelerator systems, logistics, DONES performance).
   Notes attach only to those papers (checked: 0 of 1270 local corpus PDFs match), so on every local set the
   prompts equal v125's; they add figure-only facts when the server corpus holds those papers. Figure notes have the
   best live record (v73 +3). Upload if v121 is not below ~65; if v121 drops, use `submission_v127_dones_notes_candidate.zip`
   (v121 + notes, no library pruning) only after the cause is found.
Rejected 30 Oct: v126 (DONES "how is X calculated" note: 0 gain on its only target, sample_05).

# 30 Oct — v124 (v121 + PRF) scored 53.33 LIVE (-14.8 vs 68.10). PRF dropped.

Queue now:
1. **`SUBMIT_THIS_v121_intents.zip`** (f5cb6693…) — v124 minus PRF. Isolates the cause: ~68+ means PRF did it;
   ~53 means the answer-side layers (v115 gate / v120-v121 notes) did, then try v117, then v114.
2. `submission_v125_lean_library_candidate.zip` — v121 + pruned library (-1153 generic AI papers, -16k
   reference/ack/boilerplate chunks; 413 -> 313 MB) + lossless table speed-ups. Contexts: AI unchanged, DONES
   95% passage overlap, coverage equal; exact answer A/B +2/-3 (noise-level). Only after v121 holds live.
Do not upload v122/v123 (built on v121 + keyword variants; wait for v121's live result).

# Upload queue — updated 29 Oct (supersedes the queue below)

1. **`SUBMIT_THIS_v121_intents.zip`** (f5cb6693…) — v117 (68.10 search + compute gate + typo fix) + question-type notes
   for AI why/challenge/list questions. Exact local vs v117: AI +7 / −1, DONES 0 (on v114's contexts / v93 for AI dev).
2. **`SUBMIT_THIS_v124_prf.zip`** (c49b0a5d…) — v121 + RM3 pseudo-relevance feedback in the BM25 side of the fusion
   (overnight sweep winner: context coverage up on all three AI sets and DONES dev; see results/OVERNIGHT_20261029.md).
   Only paperdb.py differs from v121; index/scorer untouched; falls back to plain BM25 on any error. Judged live.
3. `SUBMIT_THIS_v122_intents_iso.zip` (09af23d7…) — v121 + isotope query variants. Sweep: no coverage effect; low priority.
4. `SUBMIT_THIS_v123_intents_compound.zip` (1524dbee…) — v122 + compound bridging. Sweep: mixed; low priority.
Keep a step only if its live score is not lower than the previous one.

# Upload queue (one per day; each adds ONE query-side keyword change on top of the previous; scorer untouched)

1. `SUBMIT_THIS_v117.zip` (f6b037d3…) — v114 search (live 68.10) + v115 compute gate + v109 typo/arith fixes.
2. `SUBMIT_THIS_v120_why.zip` — v117 + reason-first note for AI "why" questions (exact local: +4/−1 AI, DONES 0).
3. `SUBMIT_THIS_v118_iso.zip` (81b1d88d…) — v117 + isotope query variants (be7 ↔ 7be ↔ be-7; RaulGhisa BM25 v2).
4. `SUBMIT_THIS_v119_compound.zip` (e267c161…) — v118 + compound bridging (ifmif-dones ↔ ifmif dones).
Keep a step if its live score is ≥ the previous one's; otherwise drop it from the next build. Local tests cannot judge
keyword-search changes (v114: −4 locally, 68.10 live), so these are judged live.

# 29 October 2026 — LIVE 68.10 at 2498.3 s (new best; most likely v114, Raul-style query stopwords)

Next candidate: `dist/SUBMIT_THIS_v117.zip` = v114's paperdb (query stopwords + dedup) + v115's main (broader
compute gate, gated; +1 DONES / 0 losses locally) + v109's typo/arith fixes.

# 29 October 2026, ~01:00 — next upload: v115

**`dist/SUBMIT_THIS_v115.zip`** (sha256 6f78fffb…) = v109 + broader computation gate for non-paper questions.
Exact local A/B vs v109 over 190 questions: only 3 questions change (sample_06, 2 DONES dev); DONES dev 117919
wrong→right; no losses. v109 itself = v106 + typo guard (+1 AI, 0 losses). All other files server-proven.
v112/v111 (zeroed-IDF floor) gave error 20 on the server and were locally worse; v114 (stopwords) runs but was locally
worse on AI.

# 28 October 2026, 23:00 — upload choice

**Upload: `dist/SUBMIT_THIS_v109.zip`** (sha256 ebcdfa20…; verified identical to the tested v109 folder; preflight
passed). v106 (65.24) + acronym-safe typo fixer (4/255 local search queries change, each from a corrupted model name
to the correct one) + arithmetic checker (0/190 replayed answers change). Prompt unchanged.

Optional, user-requested, UNTESTED: `dist/OPTIONAL_UNTESTED_v111.zip` (sha256 deca2cb1…) = v109 + BM25 stopword-floor
removal and query-token dedup (RaulGhisa BM25 v2). Changes every question's keyword ranking; no answer-level test.

Rejected tonight: v110 isotope-aware search (sample_04 right → wrong). Details: results/TASK_20261028.md.

# 21 October 2026 — v109 audit (pending the user's confirmation of its live score)

v109 differs from v106 (65.24) only in `typo_fix.py` and `arith_check.py`. Measured on all 255 local questions: the
typo fixer's search query differs from v106 on 4 questions (all AI), and in each v106 had corrupted a name
(MSANet->Manet, ZeroC->Zero, CAPTCHAs->Catches, MFLOPS->Flops) while v109 leaves it intact; the arithmetic checker
changed 0/190 replayed answers. If v109 scored ~58, the package cannot explain a -7 drop: the leaderboard itself would
vary by several points between near-identical submissions (live record: v84 60.48, v101 58.57, v106 65.24,
v108 61.90). Decisions must then rest on changes far larger than one question, not on single live scores.

# Latest result — v108: 61.900

User-reported regression from v106 65.24 (-3.34). v108 is no longer recommended. v109 remains unverified; do not infer it fixes the loss. See results/v108_regression/REPORT.md.

# Current files — 20 October 2026

User-requested combined option: `SUBMIT_THIS_v108_combined.zip`.
Narrow alternative: `SUBMIT_THIS_v109.zip`.
Preserved baseline only (already submitted): `SUBMIT_THIS_v106.zip`, score 65.24.
Neither new candidate has demonstrated a score improvement. Packaging checks passed.

Cleanup removed 26 obsolete/duplicate ZIPs and v104/v105/v107 generated directories. See `results/cleanup_20261020/NOTES.md` and its manifest. Earlier recommendations and paths below are historical and may refer to deleted files.

---

# Update — 18 October 2026 — v106, gated derive (SUBMIT THIS)

**Next upload: `dist/SUBMIT_THIS_v106.zip`** (= `submission_v106_derivegated_candidate.zip`, sha256 e2c9b13c…, preflight
passed). v93_base + the v101 derive sentence applied ONLY to questions classified as computations
(`answer_intent.intent == 'compute'`). v101 (sentence on every question) scored 58.57 live; this keeps its one real
fix and nothing else. Exact A/B: 186/190 dev answers byte-identical to v93_base; of the 4 compute questions, sample_09
wrong → right, samples 03 and 15 stay right, scidqa_869 stays wrong. Net +1 DONES, 0 losses.
If v106 scores below v84's 60.48, the cause is outside the gate (notes, v84→v93 changes): next test v93_base.

# Update — 17 October 2026, ~23:45 — derive prompt (v101)

**Recommended next upload: `submission_v101_derive_candidate.zip`** (rebuilt 18 Oct, sha256 73dea8ea…, preflight passed) = v93_base
with 224 verified notes (adds FZKA 6218 flux/damage/activation maps; A/B 220 vs 224 notes: samples and DONES dev identical) plus ONE prompt sentence: "If the asked quantity is not stated but follows from values in the context
(for example a total from its parts, a ratio, or a physical quantity from its defining formula), compute it and give the
result." Only `system_prompt.txt` differs from v93_base. Package-faithful A/B, strict judge, same contexts:
samples DONES 0.80 = 0.80, AI 0.667 → 0.600 (−1, sample_23 near-identical answers); DONES dev 0.689 → 0.711; SPIQA 0.867 →
0.883; SciDQA 0.650 → 0.667. 13 gains / 11 losses over 190 questions (noise level), but the targeted gains are genuine
(sample_09 now computes the building volume; dev 403 states 60 K per revolution). Answers ~7% longer. Fallback:
`submission_v93_base_candidate.zip` (sha256 a459b68a…, same 224 notes, original prompt).

New notes since the last update: EVEDA Figs 1, 4 (site layout with the full building/area list), 5, 6, 8 (LIPAc vs IFMIF
energy/power stages), 13–17, 24; remote maintenance Figs 3–5, 13–18, 28, 34; beam-profile lecture Figs 8, 20, 24, 26, 30,
34; shielding Figs 3, 4, 8; fluence-scanner Figs 7–10. A/B of 207 vs 184 notes: samples equal, DONES dev equal (one
noise flip).

# Update — 17 October 2026, evening — invisible tables

**Recommended next upload unchanged: `submission_v93_base_candidate.zip`, rebuilt** (sha256 72dee8a4…, preflight passed):
same code, now 184 verified notes (was 149). New: notes for tables that have no text layer (image or Type3-font tables,
found by `optimizer/raster_tables.py`), among them EVEDA Table 2, the table behind public sample_06's reference;
nitrogen hot trap Tables 1–2 and Figs 1–5; scanned JAEA pages (`optimizer/scanned_pages.py`); Redundancy/Big Data
Tables 1–4; ATR/MURR tables; HL-LHC Table 8.2. Package-faithful A/B, strict judge: samples DONES 0.80 = 0.80 (sample_07
nitrogen trap genuinely fixed, sample_09 noise), DONES dev 0.667 = 0.667 (5 contexts changed, no flips).

# Update — 17 October 2026, ~05:00 — v91 post-mortem

**v91 scored 53.81 (v84 60.48).** Cause: the hard 160-token cap (from v88) left 20–28% of answers unfinished; the local
judge passed them. Full analysis: `results/V91_POSTMORTEM.md`; change ledger: `results/CHANGE_LEDGER.md`.
**Recommended next upload: `submission_v93_base_candidate.zip`** (sha256 9a67147d…): v84's answer behaviour, no fork
pools, plus answer-neutral improvements (140 notes, note-label fix, query-expansion cache, prompt lookup, arithmetic
check). Do not upload v88–v92.

# Update — 17 October 2026, ~02:00

- **v90** (`submission_v90_intent_candidate.zip`): v88 + question-aware guidance (target document + intent line), per-part
  length budget, arithmetic check, 140 verified notes. Package-faithful test (`optimizer/package_eval.py`): samples
  DONES 0.70 → 0.90, AI 0.53 → 0.67 (read: +2 genuine); DONES dev 45 tie 0.733.
- **v91** (`submission_v91_colormap_candidate.zip`, sha256 338844e3…): v90 + colour-map reading of raster figures with
  the bundled 6 MB OCR (`figure_colormap.py`, `figure_ocr.py`, `ocr_crnn.pt`; 40 s cap per document). Full pipeline run
  on the 226-document corpus clean; 20/25 sample contexts identical to v90, 5 differ by one passage.
- **v92** (`submission_v92_fastgen_candidate.zip`, sha256 5a6b68f7…): v91 + (1) self-checking compiled decoding (static KV
  cache; kept only if ≥15% faster after warm-up, otherwise prompt lookup; tested state machine and identical answers on a
  tiny model), (2) GPU similarity product in search (24/25 sample queries give identical top-20; 0.46 → 0.075 s/query
  even on CPU). Expected to save ~100–200 s in search and, if compilation pays off on the H100, a share of generation.

# Update — 16 October 2026, afternoon: new benchmarks confirm v88

New AI-paper dev sets (`optimizer/make_spiqa_dev.py`, `optimizer/make_scidqa_dev.py`, `optimizer/bench_eval.py`, routed judge):
- SPIQA test-B, 60 figure/table questions (QASA papers, 120-PDF corpus): v84 0.850 (159 tokens), v88 0.867 (129), v86 table rows 0.900, v89 = v88 + table rows 0.867 (2 verdicts flipped, one each way: the v86 gain was noise).
- SciDQA, 60 reviewer questions (30 papers + 70 distractors, OSF full texts loaded with a restricted unpickler): v84 0.533 (206 tokens), v88 0.550 (142).
**Upload stays `submission_v88_fast_w100_candidate.zip`.** v89 (`dist/submission_v89_table_rows_candidate.zip`) is neutral and kept only as an alternative. PeerQA's server shows a bot check: download manually if wanted. NuclearQA (100 questions) is downloaded but closed-book, not yet used.

# Update — 16 October 2026, 06:00

**Recommended next upload: `submission_v88_fast_w100_candidate.zip`** (SHA-256 `96e7e8a47acd8a21ae31a581cd51d5afbac3e549629b4d84fb4ea754b8a068ae`, 413 MB, preflight passed; full `answer()` path smoke-tested with a tiny model). v88 = v87 (below) + "Keep the answer under 100 words" (was 150) + `MAX_NEW_TOKENS = 160` (was 800) + 17 new verified figure notes (135 total; lithium systems Figs 13, 20, 22, 24, 25; DONES neutronics Figs 29, 41, 47, 48, 55, 56, 58, 60, 61, 66; remote maintenance Figs 21, 27).
Evidence (routed judge, 25 public samples + 40 QASA, `optimizer/length_probe.py`, `optimizer/cap_probe.py`): under-150 0.55 / 0.80 at 196 tokens; under-100 0.567 / 0.825 at 156 tokens; under-100 + 160-token cap 0.617 / 0.825 at 131 tokens (24 of 65 answers cut, none lost); a 120 cap starts to lose a QASA answer. Word limits below 100 barely shorten answers (the model overshoots them). Fallback: v87 (same code, 150 words, cap 800).

# Update — 16 October 2026, 05:00 (overnight)

**v84 scored 60.48 at 1,991.2 s** (v73: 60.48 at 2,580.8 s). Target: second place's ~641 s without losing accuracy.

**Recommended next upload: `submission_v87_fast_candidate.zip`** (SHA-256 `c1a63d369e5cae8966da53796ad1ebd9732f44994b5cebb0a82c48f64466132e`, preflight passed). It is v85 (v84 + figure-note labels kept and notes never pruned) plus speed changes that leave contexts unchanged:
1. `find_tables()` only on pages that mention a table (or follow one): 495 → 183 s CPU on the 225 public PDFs; the 614 tables dropped are mostly figure-internal text; sample coverage 0.6233 → 0.6228.
2. Corpus PDFs parsed in parallel fork workers (15-min timeout, sequential fallback); verified identical output with spawn workers.
3. Query-expansion sense check no longer re-stitches whole documents for every acronym (2.3 of 3.1 s per question on CPU); term mining in a fork pool. Final contexts identical to the pre-patch build on all 25 samples.
4. Prompt-lookup decoding (`prompt_lookup_num_tokens=10`, transformers built-in, no extra model): ≤1.41× fewer forward passes on 70 real answers; same as greedy except at near-ties.
Expected: roughly 900–1,100 s, same accuracy. Answer-length probe (`optimizer/length_probe.py`, 100/80/50-word limits) is running; if a shorter limit holds accuracy it becomes v88.

Rejected tonight: rebuilt table rows (v86; `optimizer/table_rows.py`): coverage neutral on samples and DONES dev; self-consistency (adds generation time). Judge: `binary_judge.grade_routed` (key-point rubric for AI) agrees with strict grades 45/50 vs 36/50.

# Update — 14 October 2026, 22:00

**Recommended next upload: `submission_v71_combined_candidate.zip`**
SHA-256 `715315b46fa04e92de6fe37a2389530f84e2c5ba0103ca8172e19ccc8ae2a616`, 412,600,230 bytes (481,014,921 uncompressed). Preflight passed (`results/preflight_v71.json`).

Contents: V66 code (scored 55.4) plus a 3,004-paper library that is consulted only for facility/accelerator questions (`_LIBRARY_DOMAIN` routing; V67, which used the library everywhere, was harmful); typo correction of the retrieval query only (`typo_fix.py`; 114/143 injected typos restored, 0 false corrections on clean questions); and a premise-conflict note in the answer request (`premise.py`; fires on 1 of 503 dev questions).

Local binary-judge evidence against V66 (Q4 OLMo, so indicative only): all 110 dev questions 0.827 → 0.836 (3 better, 2 worse); DONES 0.782 → 0.800; AI unchanged; 40 sample-like questions 0.875 → 0.900; 25 public samples 0.80 → 0.76 (sample_01: both answers borderline). Mean answer length 371 → 376 tokens. The effect is within the measured noise floor (an identical rerun gives about 4 better / 2 worse), so this is a small, low-risk gain, not a proven jump. Fallbacks: `submission_v70_premise_candidate.zip`, then V62 (57.14).

Calibrated check (22:20): strict grading of the 25 public samples by Claude gives v71 0.56 balanced (DONES 6.5/10, AI 7/15), in line with the leaderboard. Evidence-first answering (`prompts/evidence_first.txt`) graded 0.53 and the concise prompt 0.40, so neither is used. Details: `results/atlas_kb/strict_grades_samples.json`, `optimizer/kb.py`, `optimizer/failure_map.py`.

Later the same night, also strictly graded and rejected: a KEEP-or-rewrite verification pass (`optimizer/verify_pass.py`; kept 24/25 drafts including every wrong one) and worked examples in the prompt (`prompts/fewshot_style.txt`; 0.47, though 35% shorter). Whole-section context for named papers was not built: v71 already fills ~9k tokens from the named paper in source order.

Figure work (00:00, folder `dist/submission_v72_figures_candidate`, not zipped): v71 plus (a) `figure_data.py`, model-free derendering of vector line plots into text tables at indexing (61 figures from 21 DONES PDFs in 12 s), and (b) `figure_notes.json`, pre-written figure descriptions matched by file name or title, each verified against its paper by `optimizer/figure_atlas.py check` (caption present, every number in the text or a recorded reading, no conflict with values the text states, agreement with the decoded curve). On 4 figure-only questions: v71 0/4, plot tables alone 0/4 (rarely retrieved), with notes 4/4. Only 4 figures (one paper) are described so far, of 620 captions in the DONES PDFs; not yet checked for regressions on the 110 dev questions or for indexing time, so v71 remains the upload. Samples 04 and 08 depend on figures in documents absent from the local corpus.

**16 Oct 00:55 — recommended upload: `submission_v82_short_answers_candidate.zip`** (SHA-256 `ab136974466eb6d68d6bf4544f60c8931fa36768425e22e9d6f9474897aa90ee`, preflight passed). V76 code + prompt-GA winner 9c3c5b3804 (answer-first, "under 150 words", values/units/names/mechanism) + lossless dedup keeping headers + reranker pruning of the least relevant 30% of passages + MAX_NEW_TOKENS 512. Evidence: 40 QASA AI 0.80 vs v76 0.80 (3 better/3 worse) at 200 vs 358 answer tokens; 25 public samples local judge 0.85 vs 0.85 at 164 vs 371 tokens; strict grading of the samples 0.58 (v71 0.56); context ~7.0k vs ~10.1k tokens. Expected: same accuracy, much lower inference time. Prompt GA: `optimizer/prompt_ga.py`, results `results/prompt_ga/`; packager `optimizer/package_ga_winner.py`. Finding: the 45 synthetic DONES dev questions are generated from our own library and include off-target topics (F4E finance, ITER, IsoDAR); select on the 25 public samples + QASA instead.

**15 Oct 11:55: V77 (`dist/submission_v77_math_text_candidate`, not zipped) = V76 + `math_text.py`**, which restores powers of ten, unit exponents and subscripts flattened by PDF text extraction ("2.4 x 1010 n/cm2/s" -> "2.4 x 10^10 n/cm^2/s"; 11,409 restorations over 225 PDFs, +6.5 s indexing; `python optimizer/math_text.py explain <pdf>` lists every change). Samples 25 vs V76: 0.92 -> 0.84 (0 better / 2 worse: sample_05, sample_17). The changed extraction also shifts chunk boundaries, so retrieval reshuffles even where no exponent is involved (sample_17 is an AI question with no exponent); treat this as noise until the overnight search reports. **Upload V76, not V77, until then.** Overnight search: `optimizer/ga_overnight.py` (PID started 11:38, 10 h budget), results in `results/ga_overnight/REPORT.md`, `progress.log`, `ledger.jsonl`.

**Recommended next upload (04:00, 15 Oct): `submission_v76_v73_more_notes_candidate.zip`**, SHA-256 `adc1033ce615a75a4bc20ebfc3c87e144ec99fd8714e3e5aafc6b9c46513ce6b` (12:25 build, 118 notes; `main.py` byte-identical to V73), preflight passed. It is the V73 package that scored 60.48 (folder verified identical to the uploaded ZIP) with only `figure_notes.json` extended from 36 to 118 verified figure descriptions (new: DONES neutronics status paper Figs 3, 5-13, 16-40 and 43-44 incl. HFTM flux, dpa, gas/dpa, heating, decay heat, TC dose maps; lithium systems paper; JAEA-Review 2008-008 Be-7/dose Figs 5.3-5.10; EVEDA Figs 10-12/26; Transverse Beam Profiles Figs 7, 9, 11, 14; lithium systems Figs 3, 4, 18, 26; Shielding Figs 2, 6; LiLiT Figs 7, 16; compact-cyclotron FPNS Figs 13, 14; IFMIF neutronics thesis Figs 4.5, 5.5, 5.10, 5.13; fluence-scanner Figs 1, 3; DONES neutronics Figs 49-53; EVEDA Figs 2, 7, 22, 23; ITER CXRS thesis Figs 1, 2, 15, 60, 61, 70; MYRRHA space-charge thesis Figs 2.3, 4.3, 4.5, 5.2; neutron-photon paper Figs 1, 2; LIPAc discharge suppressor Figs 1, 7, 8; DEMO material scoping Figs 1, 4; LiLiT Figs 4, 6; Transverse Beam Profiles Figs 10, 13, 23). Local check against V73: DONES 45 0.800 -> 0.822 (1/0), samples 25 0.96 -> 0.92 (sample_01, which flips between runs); neutral within noise. Every note passes `optimizer/figure_atlas.py check`.

Overnight evaluation (same-corpus baselines): QASA 40, V71 0.875 vs V73 0.825 (0 better/2 worse) and V75 0.825 (1/3), within the ~6-flip noise floor and contradicted by V73's hidden +3.3; 25 samples V71 0.92 -> V73 0.96 and V75 0.96 (sample_01); DONES 45 unchanged (0.822). V75 (`dist/submission_v75_figures_gated_candidate`: automatic figure passages only for numeric questions, at most 2 per context) is kept as an alternative if a future upload shows AI losses; it cannot be separated from V73 locally.

**Result 15 Oct ~03:00: V73 uploaded by the user and scored 60.48 (inference 2580.8 s), best so far (V62/V57 57.14, V66 55.4).** The local warning below did not transfer to the hidden set.

**Overnight 15 Oct, 02:00 — (superseded) do not upload V73.** `submission_v73_figures_candidate.zip` (V72 + model-free figure passages for every PDF, SHA-256 `4c184a08…fdea`) lost answers on the 40 QASA AI questions: binary 0.900 -> 0.825 (0 better / 3 worse); figure passages appeared in 34 of 40 AI contexts and displaced the evidence (e.g. the Table 8 example in ai_paper_21_4). On 4 figure-only questions the passages alone (notes off) answered 3/4 locally (2/4 strict). V74 (`dist/submission_v74_figures_capped_candidate`, in test) caps figure passages at one per context and drops the duplicated citing sentences. Until V74 is shown not to lose answers, **V72 is the upload**.

**V72 zipped (00:35, 15 Oct): `submission_v72_figures_candidate.zip`**, SHA-256 `26faa4f44c158ec2a42ddb61b5eedbdb818f57a2f818ef87310d3ada74dbcbe5`, 412.6 MB, preflight passed (`results/preflight_v72.json`). V71 plus 36 verified figure descriptions (`figure_notes.json`, 8 DONES papers) attached at indexing when a corpus file matches by file name, title, or by the figure's caption printed in it. The plot decoder (`FIGURE_DATA`) is shipped but off: it costs ~100 s per 225 PDFs and was rarely retrieved. Evidence: DONES dev 45, v72 vs v71 binary 0.822 -> 0.822 (0 better / 0 worse); 4 figure-only questions 0/4 -> 4/4 (with notes). Downloaded open-access sources (`data/eval_corpus/dones_extra/`, also copied into `public_complete/added`): "The lithium systems of the IFMIF-DONES facility" (Nitti et al., Nucl. Fusion 65 122004, 2025, CC BY 4.0), which contains sample_08's answer (Table 4: ICS 2.015 l/s, about 2%) and fixes sample_08 for both v71 and v72 when present; "Status of DONES neutronics, source terms analyses and radiation protections" (Qiu et al., Nucl. Fusion 65 122013, 2025, KIT open access). Sample_04's exact source (heat-exchanger radionuclide evolution, Fig. 8, basic corrosion model) was not found; the closest open candidates are those two papers; the likely sample_05 source, Frisoni et al. 2020 "Nuclear assessment of the IFMIF-DONES lithium target system" (FED 157, 111658), is paywalled and its ENEA repository copy blocked automated access.

Rejected tonight on answer tests: 16k context budget (110: 7 better / 10 worse), requirement checklist, per-node retrieval, concise prompt.

# Submission packages — 13 October 2026

**Recommended: `submission_v62_named_candidate.zip`**
SHA-256 `1aeb79833d5ad6a2ba2713f36e5d109eaf9f153811e1a576ad54a542daf6ea44`, 346,299,560 bytes (400,316,515 uncompressed). No competition score.

`submission_v64_breadth_open_candidate.zip` (SHA-256 `c07fbad4e731e7771ed328da86d951aebb1659646350dd4d8dc11bf984c0d737`) is **not recommended**: it did not win the answer-graded comparison on the public questions (see "V64 answer comparison").

| ZIP | Status |
|---|---|
| `submission_v64_breadth_open_candidate.zip` | V62 code, 3,004-paper library, `ARXIV_K = 8`: library passages compete with supplied passages in the reranker for every question. Context-level evidence only. |
| `submission_v63_breadth_candidate.zip` | V62 code, 3,004-paper library, library used for named papers only. Measured nearly inert (see below); no reason to prefer it over V62. |
| `submission_v62_named_candidate.zip` | V57 plus named-paper retrieval with the common-word fix. Partly answer-graded. |
| `submission_lean_v57_consolidated.zip` | Previously scored baseline; fallback. |
| `submission_v61_named_candidate.zip` | Superseded by V62: matched "stable FCMs" to a distractor titled "STABLE: ..." and displaced the correct paper (public sample 17). |
| `submission_v61_prompt_candidate.zip` | C008 prompt rejected: inconsistent apparent grading gains and longer answers. |
| `submission_v61_hybrid_candidate.zip` | C004 prompt rejected: lost the fixed validation comparison. |

(Superseded: V62 and V66 have since been uploaded and scored 57.14 and 55.4.)

## What V62 changes relative to V57

Same prompt, database and models. `main.py` enables identity matching and `source_identity.py` is added: when a question names a paper (arXiv ID, full title, or a branded method name written as a name), passages from that paper are retrieved from both the supplied and bundled documents and ranked first. V62 additionally requires a method-name mention to be written as a name (a digit, an inner capital, or a capital away from the start of the question), so an ordinary lowercase word cannot name a paper.

## Evidence (all 25 public challenge questions, sample corpus of 180 PDFs)

- 18 questions name no matched paper: context identical to V57, so the answer is identical.
- 7 questions match a paper; 6 contexts change (samples 11, 13, 15, 19, 20, 22). Each matched source is the paper the question names.
- Reference facts absent from the V57 context and present in V62: sample 11 (OneSearch paper not in V57's leading sources; "balanced k-means", "collapse"), sample 15 and 19 (WinStat paper absent from V57 context), sample 20 (ZeroDiff instead of ZeroDiff++).
- Samples 13 and 22: the named paper already led; its share of the context increases, reference facts retained.
- Sample 17: V61 false match removed; context equals V57.

Answer-level grading covers only the six questions of the earlier targeted run (samples 1, 6, 11, 15, 22, 25; V61 contexts, which equal V62's for these): independent grades 0.583 -> 0.750; order-reversed paired audit 1 win (sample 15), 0 losses, 4 ties, 1 unstable (sample 11). Samples 13, 19 and 20 have **no generated answers**: the GPU driver faulted during this session and the 32B model was not run again. Their evidence is context inspection only.

## Library breadth (V63, V64)

The 3,004-paper library adds 747 papers to V57's 2,257, including the AI-for-accelerators and AI-for-DONES sources. Measured on the 180-question pool (public samples, QASA `ai_paper`, `physics`, three synthetic families) against the 180-PDF sample corpus, CPU only, **no answers generated**:

- V63 (named papers only): contexts built for 64 questions (all 25 public, every fourth of the rest); 1 differs from V62. Named matches over all 180 questions: one more question (`syn2-dones-21`, where "Geant4.10.7" matches a Geant4 paper — a tool mention, not a citation) and one extra source for sample 13.
- V64 (`ARXIV_K = 8`): 60 of 64 contexts change. Share of reference terms present in the context (same token budget):

| Family | n | V62 | V64 | questions up / down by > 0.02 |
|---|---:|---:|---:|---:|
| public samples | 25 | 0.736 | 0.754 | 10 / 2 |
| QASA `ai_paper` | 10 | 0.522 | 0.586 | 8 / 0 |
| `physics` | 10 | 0.589 | 0.631 | 3 / 0 |
| `syn-ifmif-dones` | 4 | 0.754 | 0.866 | 3 / 0 |
| `syn2-ai` | 8 | 0.745 | 0.744 | 0 / 0 |
| `syn2-dones` | 7 | 0.631 | 0.723 | 5 / 2 |
| all | 64 | 0.670 | 0.711 | 29 / 4 |

Term coverage is a retrieval proxy, not a score. The QASA and `physics` source papers are not in the sample corpus, so those rows show what the library supplies when the supplied folder lacks the source. In all six named-paper public questions the named paper still leads the V64 context.

Earlier answer-graded evidence for a similar configuration (GA seeds `c000` and `c001`, same prompt, 53 train questions, built with the old over-matching identity code): open library retrieval 0.604 against 0.481, 19 wins and 9 losses; by family it won on `syn2-ai` (8/3) and `syn2-dones` (8/0) and lost on public samples (1/3, n = 9) and `syn-ifmif-dones` (1/2). An earlier log line reports the opposite order on the first train pass (0.6708 against 0.6458). The synthetic questions were written from library papers, which favours the library.

Literature packets from the Paper Atlas audit tool (`results/submission_breadth_v63_20261013/lit_*.md`, abstracts only): the retrieved work argues for reranking and for expanding to other sources only when evidence is judged insufficient, and warns about semantically similar but irrelevant passages. None tests this pipeline. A sufficiency gate on library retrieval is the next change those abstracts suggest; it is not implemented.

## V64 answer comparison (25 public questions, 32B model, V57 prompt)

- Independent grades: V62 0.56, V64 0.60; V64 higher on samples 6, 19, 24 and lower on 18. Mean answer length 406 against 423 tokens; no truncation.
- Order-reversed paired audit (calibration passed): 0 stable wins, 2 stable losses (samples 5 and 23), 13 ties, 10 unstable. Most unstable pairs flip with answer order, so the grader has a position effect and the independent +0.04 is within its noise.
- None of the three independent "wins" survived the paired audit. V64 therefore fails the gate used for the earlier candidates and V62 stays recommended.
- The other 39 pool questions (QASA, physics, synthetic) were not answered: that stage was stopped for time. Its cached answers are in `results/submission_breadth_v63_20261013/answers.jsonl`; rerun `optimizer/deadline_breadth_answers.py` to finish it.

Files: `results/submission_breadth_v63_20261013/answer_report.json`, `pair_public/pair_audit.json`.

## Checks

- `optimizer/test_source_identity.py`: 20 tests pass, including the new common-word case.
- `optimizer/submission_preflight.py`: CRC, folder/ZIP byte equality, entry point, SQLite quick check pass (`results/submission_identity_v62_20261013/preflight.json`).
- The packaged folder indexed the 180-PDF sample corpus and built all contexts on CPU in about 9 minutes; GPU indexing in the competition environment and the one-hour runtime have not been remeasured for V62. The added work per named question is one catalogue scan (cached) and up to 120 more reranker passages.

- V63 and V64 pass the same preflight (`results/submission_breadth_v63_20261013/preflight.json`, `preflight_v64.json`). The 3,004-paper database has never run in the competition environment; its load time and memory there are unmeasured.
- The genetic-search prompts (C004, C008) are not used in any recommended package and were not re-tested.

Contexts: `results/submission_breadth_v63_20261013/contexts_k8.json`; `results/submission_identity_v62_20261013/contexts.json`; V61 run on all 25: `results/submission_identity_full_20261013/`.

## Competition result and follow-up (14 October 2026)

- `submission_v62_named_candidate.zip` scored **57.140**, identical to V57 (57.140). The named-paper change made no measurable difference on the hidden test.
- V64 against V62 on all 64 sampled pool questions (independent local grades): 0.609 against 0.445, 21 higher and 4 lower. Public samples 0.60 against 0.56 (paired audit: 0 stable wins, 2 stable losses); the other families 18 higher and 3 lower. Their source papers are absent from the sample corpus.
- Reranker gap (best library passage minus best supplied passage, `gate_signals.json`): every V64 loss has a gap below 4; above 4 there are 13 higher grades and none lower. A gate at that margin is not implemented or validated out of sample.
- `dist/submission_v65_named_candidate/` (folder only, not zipped): matcher also reads a method name given in parentheses in a title and a shortened quoted title. Against V57 on the 25 public questions: independent grades 0.48 to 0.58; paired audit 2 stable wins (samples 15, 19), 0 losses, 22 ties, 1 unstable. Adds matches for samples 12 and 24 only, out of 180 pool questions.
- The local grader returns invalid JSON for some long answers and records 0 (samples 5 and 23 in the V64 run).

## Overnight 14 October: evaluator rebuilt around the official metric

The organisers' Evaluation page states a hidden LLM judge with **binary** verdicts and **domain-balanced accuracy** (DONES and AI each half); 50 of 100 questions on the live leaderboard; one submission per day; final deadline 30 November 2026. The 0/0.5/1 local rubric used until now does not match this. Full write-up: `results/prompt_optimisation_20261014/EVALUATOR_AND_OPTIMISATION.md`.

- New local evaluator: `optimizer/binary_judge.py` (reference accepted 48/48, wrong answer rejected 47/48, same verdict on repeat 196/200), `optimizer/dev_eval.py` (paired, domain-balanced), source-complete corpora in `data/eval_corpus/` (public sources, 40 QASA papers, source texts for 45 synthetic DONES questions).
- `submission_v66_titles_candidate.zip` (SHA-256 `1c4eebdf0c5b2f2a91fcbfdf6313f4822b692b122fc32f75adbbc04b87118f2f`): V62 plus the small-capitals title fix and the V65 matcher. Against V57, binary: 6 verdicts to correct and 2 to incorrect over 110 dev questions; not significant. Preflight passed.
- Rejected under the binary judge: premise-check prompt sentence (5/4), half evidence budget (no change), completeness prompt (2/1, neutral).
- Library with sources present (V67, not zipped): AI 4/7, DONES 4/2 verdicts gained/lost; domain-balanced 0.836 to 0.759 on the 65-question set. Do not submit V64 or V67.
- Library routed to facility questions (V68, folder only): 1 gained, 0 lost over 110. Not worth a submission yet.
- **Next submission: `submission_v66_titles_candidate.zip`.** It cannot be distinguished from V62 locally at 95% confidence; it is the only candidate whose changes are bug fixes with a mechanism.

## Result 14 October: V66 scored 55.4 (reported by the user)

Lower than V62 and V57 (57.14). The local binary comparison (6 gained, 2 lost over 110 dev questions, not significant) did not transfer, as V62's local gain did not. **Best scored packages remain `submission_lean_v57_consolidated.zip` and `submission_v62_named_candidate.zip` (57.14).** A difference of about 1.7 points is one or two questions on the live half of the benchmark.


**16 Oct cleanup:** only v73 (60.48), v76 (fallback), v82 and v84 (recommended) are kept in dist/; older packages and ZIPs were deleted. Methods summary: METHODS_WHAT_WORKED.md.

