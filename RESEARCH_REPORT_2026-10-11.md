# Scientific question answering: experiments, results, and lessons

**Project:** Agentic_is_Law  
**Report date:** 11 October 2026  
**Status:** Revised after the competition regression and database breadth audit. The best recorded competition score is 55.240. V53 scored 53.810. No new improvement has been established on the competition.

> **Subsequent competition update:** The user has now supplied a score of **53.810**
> for V53/source, below the earlier **55.240** submission by **1.430 points**.
> The pasted table also corrects the deep candidate score to **47.140**, superseding
> the earlier 47.741 figure quoted below. The recommendation documented here was
> made before this result and is no longer the best competition-performing choice.
> See [the corrected results and revised decisions](results/competition_results_20261011.md).

## 1. What we set out to achieve

The objective was to improve a scientific question-answering competition submission. It must retrieve evidence from supplied documents and answer technical questions accurately, including questions about accelerator systems and AI research papers. Important details include numerical values, units, equations, named methods, conditions, comparisons, and exceptions.

The initial ambition was a 30% relative improvement over RAG. That became a more practical objective: obtain any reliable improvement over our current method. We did **not** establish a 30% competition improvement, or even a confirmed new competition win over Simple RAG.

The work nevertheless produced useful findings: a clear failure of the deep candidate, several measured retrieval improvements, a promising local prompt comparison, identified reliability problems, and a better understanding of where answers fail.

## 2. How to interpret the scores

We collected several different kinds of evidence. They must not be combined into one ranking.

| Evidence | What it measures | Main limitation |
|---|---|---|
| Competition score | Performance on the actual evaluator | Hidden questions; few submission opportunities |
| Local answer evaluation | Whether a local model judge accepts generated answers | Small samples, judge errors, different model and corpus |
| QASA gold-evidence hit | Whether the context contains a substantial match to at least one annotated evidence span | Finding evidence does not mean using it correctly |
| Evidence coverage | How much of the annotated evidence is recovered | Annotation and PDF extraction differences can affect it |
| Key-fact recall | Overlap with expected facts in another local evaluation | Different metric from QASA evidence hit |
| Gate AUROC | Whether a signal separates correct from incorrect answers | Small samples and calibration issues |
| Smoke check | Whether loading, retrieval, generation, or packaging executes | Not an accuracy result |

The headline competition scores below come from the user and saved project notes, not a fresh independent leaderboard check. Some historical Kaggle numbers survive in research notes rather than complete raw outputs. The local JSON reports provide stronger traceability for the recent paired prompt comparison.

## 3. The central result: the lean path was the better foundation

| System | Recorded competition score |
|---|---:|
| V51 fill-window (best submitted score) | 55.240 |
| V53/source (latest scored submission) | 53.810 |
| Deep candidate v2 (corrected user-provided result) | 47.140 |
| Baseline/run1prompt | 51.430 |
| Simple RAG comparator (historical notes; not the supplied table) | 57.14 |

The deep candidate was **8.100 points below V51**. V53 was **1.430 points below V51**, despite its better small local answer score. V51 remained **1.90 points below the historical Simple RAG comparator**. The hidden evaluator supplies no diagnostic breakdown, so these results do not isolate the cause of either regression.

The deep package was not merely lean with a better prompt. It used a forced research step, tool calls such as search/read/grep, citation requirements, and answer-format validation. This changed the whole answer process. The result therefore cannot isolate the effect of the new system prompt.

Our working explanation is that the additional steps increased opportunities for command errors, formatting problems, incomplete answers, and wasted generation. Several local deep pilots also returned empty answers with zero completed model calls. That exposed a reliability problem, but we cannot establish how often it occurred on the competition evaluator or how much of the score loss it caused.

**Decision:** restore a single direct answer-generation path over retrieved evidence. Keep the useful retrieval work, without the mandatory agent loop.

## 4. What improved retrieval

### Cleaning and contextualizing document chunks

The older 200-question QASA sequence showed these evidence-hit results:

| Configuration | Evidence hit |
|---|---:|
| Submitted-style 9k window retrieval | 63.5% |
| Cleaned overlapping windows | 65.5% |
| Cleaned windows plus paper-title information | 67.0% |
| Above, with top-60 cross-encoder reranking | 71.0% |
| Above, with a top-120 reranking pool | 69.5% |

Cleaning joined hyphenated line breaks and removed bare page-number lines. Adding titles helped relate passages to the paper or method named in the question. Reranking improved which evidence fitted inside the context budget. Widening the candidate pool further was not automatically beneficial.

The saved notes also report a larger **1,480-question** run: evidence hit increased from **67.6% to 69.6%** with rerank60. The smaller gain at scale is an important corrective to the more encouraging 200-question result.

**What worked:** better evidence availability and selection.  
**What remains uncertain:** how much of this translates into final answer accuracy. A separate 25-question local answer comparison scored the reranking variant below its baseline; this conflicting result must remain part of the assessment.

### Repairing the active implementation

On the same 100-question, 61-paper subset, the active paragraph/6k configuration achieved **57.0% evidence hit**. Switching to cleaned windows, a larger evidence budget, and a ten-passage per-source limit reached **73.0%**. The older tuned implementation also achieved **73.0%** on that subset.

This was a recovery of a known stronger retrieval configuration, not a new gain over it. Earlier descriptions that blurred this distinction overstated the progress.

### Context budget

On that active 100-question subset:

| Budget | Evidence hit | Evidence coverage | Actual formatted context |
|---|---:|---:|---:|
| Approximately 9k evidence tokens | 73.0% | 59.4% | 9,609 tokens |
| Approximately 6k evidence tokens | 70.0% | 56.1% | 6,407 tokens |

The shorter context saved about a third of the tokens but lost evidence. It could still reduce distraction during generation; we did not establish that trade-off through a sufficiently strong answer-level comparison. The recommended package retained the 9k evidence budget.

## 5. The clearest recent local answer improvement

We compared two prompts and two context orders on the same 25 QASA questions, using a local OLMo 7B model and a same-family local judge.

| Prompt | Context order | Accepted answers |
|---|---|---:|
| V52 baseline | Strongest passages at the edges | 17/25 — 68% |
| V52 baseline | Source order within each paper | 14/25 — 56% |
| V53 evidence-focused | Strongest passages at the edges | 20/25 — 80% |
| V53 evidence-focused | Source order within each paper | 21/25 — 84% |

The evidence prompt asks for a direct answer, coverage of every requested part, preservation of names/values/units/conditions, and avoidance of unsupported specifics.

With source order held constant, V53 gained seven answers and lost none. The saved analysis reports an exact McNemar p-value of **0.0156**. However, the closer comparison to the old edge-ordered baseline gained six and lost two: a net four answers, with **p = 0.2891** and a bootstrap interval spanning zero.

The difference between V53 source and V53 edge order was only one answer. It does not establish a reliable independent advantage for source ordering.

**Interpretation:** V53/source is the strongest completed local candidate in this comparison. It is not proof of superiority on the hidden competition. The sample was small, the judge could accept plausible but imperfect answers, and the results informed subsequent tuning.

The extended answer-generation run produced additional saved outputs, but the completed four-way judged comparison used for the submission decision remains the 25-question report. More generated answers alone do not constitute a new evaluated score.

## 6. What failed, tied, or did not justify adoption

| Approach | Recorded result | Decision or lesson |
|---|---|---|
| Forced agent/tool/citation harness | Deep 47.741 vs lean 55.24 in reported competition results | Retire this submission path |
| Fast answer judge | Reported large local wins that disagreed with the leaderboard | Do not select candidates from fast scores alone |
| Aggressive relevance cutoff | QASA hit 67.0% → 58.0% at a 0.7 cutoff; stricter cutoffs worse | Keep off |
| RRF constant tuning | Default 60: 67%; 20: 66%; 10: 65% | Retain default in that setting |
| BM25 weighting changes | Half/double weight: 63.5% vs 67% baseline | No gain in that comparison |
| Larger reranking pool | Top120: 69.5% vs top60: 71% | Retain top60 |
| Draft-expanded query alone | 63.5% → 63.5% overall evidence hit | Helped some question types and hurt others |
| Bundled KB, active 200-question comparison | Off and top4 both 70.0% hit; all question-level hit outcomes identical | Keep KB passage injection off |
| Quote-then-answer with retries | Local strict score 46.7 vs baseline 70.0; 24/25 triggered retry | Reject this implementation |
| Earlier exact-overlap packing experiment | Same 73.0% hit and 59.4% coverage; no token reduction in that run | No measured benefit |
| Term-coverage retrieval gate | 67.0% → 66.5% QASA hit | Keep off |
| Fuzzy acronym recovery | Targeted four-question check: 50% with or without it | No demonstrated gain; very small sample |
| BGE embedder replacements | Reranked variants 68.0%/69.5% vs 71.0% original setup | No reason to replace the bundled model from these results |

These findings are specific to the tested setups. They do not show that the underlying methods can never work.

### Confidence and gating were particularly unreliable

On 25 local answers, the fuzzy gate had AUROC **0.31**, context support **0.36**, and a P(True) self-check **0.61**. Some incorrect answers looked highly supported; some correct qualified answers looked uncertain.

A genetic-fuzzy gate later averaged approximately **0.64 AUROC**, below logistic regression at approximately **0.68**. The notes also flag tie-handling problems in parts of that analysis, so those figures should not be treated as a definitive comparison.

We did not obtain a dependable trigger that says, “this answer needs another expensive retrieval or generation step.” Adding a gate without that evidence would give an appearance of control without demonstrated reliability.

## 7. Promising ideas that remain unproven

### Combining first retrieval with a draft-expanded second retrieval

In an older retrieval experiment, the first context achieved **63.5% evidence hit** and a corrected union with new passages from the second retrieval achieved **68.0%**. An earlier merge lost useful content through fixed character allocations; preserving whole passages helped.

This suggests complementary evidence exists across retrieval views. It does not establish an answer-score gain, and generating a draft costs another model call. We kept it out of the deadline package.

### Constructive answering and the evidence outline

The later experimental V54 prompt asks the model to organize the answer around requested points, preserve conditions, address supported parts, and check for unsupported details. A separate evidence formatter merges exact overlapping windows, displays identical excerpts once, and retains source labels.

The formatter exposes **retrieval relevance** and **distinct source-file count** separately. Neither is calibrated truth confidence. Repetition within a document does not establish stronger support, and different files may describe the same underlying study.

The implementation handles exact text, not semantic agreement between paraphrased claims. It preserves differing statements but does not perform a complete contradiction analysis.

**Status:** implemented and packaged experimentally, but no completed answer-score comparison. The earlier deduplication experiment's neutral result is relevant contrary evidence. The V54/V56 ZIPs were subsequently deleted during cleanup; source and prompt files remain.

### Higher per-paper passage limits

A 200-question comparison of limits of 10, 16, and 24 was running when this report was prepared. Interim figures are deliberately excluded from the recommendation. The live output is `results/lean_passage_cap_eval.json`; check its `completed` field against `n` before interpreting it as a completed experiment.

## 8. What happened to genetic prompt generation?

Genetic and reflective prompt optimization were genuinely attempted. However, the earlier evolved prompts were associated with the tool-using harness. A prompt selected there is not automatically the best prompt for the lean one-call path.

The small recorded GEPA run using a 0.5B task model proposed two changes and accepted none. Its saved validation score stayed at approximately **0.1744**. That metric is not comparable to the competition score or the later 25-question answer accuracy.

The final V53 wording borrowed general lessons about precision and coverage from that work. It should be described as a curated prompt informed by the experiments, **not as a genetically optimized lean prompt with a demonstrated evolutionary gain**.

The constructive-answering idea also overlaps with earlier prompt instructions. Reintroducing an idea under a new version number does not make it a new measured improvement.

## 9. What our error analysis actually taught us

Failures occurred at several different stages:

1. **Missing source material.** A requested fact may not exist in the local downloaded corpus. Better ranking cannot retrieve a document that is absent.
2. **Extraction loss.** Equations, tables, and PDF layout can prevent useful evidence from becoming searchable text.
3. **Wrong-paper retrieval.** A semantically related paper can rank highly while not supporting the question's specific claim.
4. **Evidence omitted from context.** A correct passage may exist in the index but lose to other candidates or the token budget.
5. **Misreading the right evidence.** Local answers sometimes reversed a condition or supplied the wrong relationship even when the relevant passage was present.
6. **Incomplete answers.** Long comparisons omitted requested facts; short output limits sometimes cut answers mid-sentence.
7. **False premises and ambiguous acronyms.** The model sometimes accepted the question's assumption or failed to recover an obvious intended term.

This is why changing only retrieval, only the prompt, or only the model's confidence cannot fix everything.

## 10. Reliability improvements and supporting tools

The answer budget increased from **768 to 2,048 tokens** after local outputs were found to end mid-sentence. A recorded smoke example completed at 1,118 generated tokens, demonstrating that the old cap could prevent completion. This is a concrete defect fix, although its competition-score effect is unmeasured.

The active lean path gained bounded generation fallbacks instead of immediately losing an answer after a failure. Those fallbacks can still be less accurate, especially the question-only fallback; they are a reliability measure rather than a validated accuracy method.

Other work included repairing local chat templating, rejecting evaluation rows with zero completed model calls, saving outputs for resumption, extending the remote model keep-alive, and caching the selected evidence when comparing context orders. A later source-code fix skips the disabled knowledge-base search. The already retained deadline ZIP predates that last efficiency edit; source and packaged candidate should not be assumed byte-identical.

Paper Atlas and the literature-to-code audit tool were built to organize research, inspect benefits and limitations, and connect paper claims to actual implementation gaps. Their value is research support. They have not themselves demonstrated a competition-score improvement, and automatically generated paper summaries must not be treated as verified findings.

Literature from other scientific domains motivated targeted retrieval, evidence organization, and contradiction handling. Transfer to this competition remains a hypothesis. A technique reported as successful in biomedical QA with a different model is not automatically a suitable change to our pipeline.

## 11. Where the process went wrong

The deep candidate was promoted despite existing evidence that its harness was weaker. That consumed a submission opportunity. We also allowed promising retrieval measurements, toy prompt checks, and research-tool development to occupy too much of the deadline effort without establishing final answer gains.

Some local scores were overstated by a lenient judge. Small samples and inconsistent results made it too easy to favor a configuration based on the most encouraging number. Multiple near-identical ZIPs then made it harder to identify the recommended artifact.

These were methodological and execution problems, not just model limitations. The correction is to keep a fixed baseline, preserve paired outputs, distinguish metrics, label experiments honestly, and nominate one submission candidate with a clear reason.

## 12. Revised decision after the competition result

The retained, latest scored artifact is:

**`dist/submission_qasa_deadline_v53_source.zip`**

It combines the lean answer path, cleaned overlapping windows, title-aware hybrid retrieval, rerank60, the approximately 9k evidence budget, the V53 evidence prompt, source ordering, and a 2,048-token output allowance. Its score of **53.810 invalidates the earlier recommendation as an improvement over V51**. Keep it as an exact scored control. The original 55.240 ZIP was deleted during the requested cleanup; retained source/configuration can support reconstruction, but that reconstruction must not be called byte-identical or assigned the old score.

It is approximately **345 MB compressed**, not a tiny code-only submission. It contains two retrieval models and a database with **2,235 papers**. The larger historical **2,961-paper** database was preserved separately at `data/archives/papers_expanded_2961.db`. Database size alone is not evidence of better answers, and optional KB passage injection remains off in the recommended setup.

Cleanup removed 49 obsolete artifact files/folders, including deep and experimental ZIPs, totaling approximately 12.6 GB of removed artifacts. Useful source, experiment outputs, prompts, theory notes, and the expanded database were retained. Historical filenames in older notes may therefore refer to deleted packages.

### What we can honestly claim now

- We identified and retired a substantially worse competition candidate.
- We measured improvements in evidence retrieval and repaired concrete reliability issues.
- A promising local prompt improvement failed to transfer to the competition.
- We now have evidence of both missing source coverage and failures to select existing evidence.
- We have **not** established that a new package beats V51 or Simple RAG on the competition.

### The next useful work

The passage-limit experiment is complete: on the same 200 questions, cap 10 found evidence on **70.0%**, cap 16 on **73.5%**, and cap 24 on **76.0%**. Cap 24 gained 13 question hits and lost one, at approximately the same total context size. This justifies an answer-level ablation, not a submission-gain claim. Compare cap 24 with cap 10 while keeping the prompt, model and context order fixed before searching prompt combinations.

## 13. What the breadth audit changed

The shipped database contains 2,235 papers and 194,810 readable chunks; the expanded archive contains 2,961 papers and 266,054 readable chunks. Neither count establishes coverage of the competition. The supplied 32 publisher/repository homepages are a source scope, not an enumerable competition paper inventory. **100% coverage cannot be certified from those URLs.**

The lexical audit found no ONB-MACF, WinStat, ThinkMore, or “Fairness by Brute Force” matches. OneSearch occurred in mentions without a matching paper title. These are acquisition leads; spelling, title differences and extraction losses can produce false negatives. An unrelated ML table also produced a false positive for a beryllium numerical probe. Inspect passages and paper identity rather than interpreting raw keyword counts as answer coverage.

The ONB-MACF and OneSearch primary-source preprints have been downloaded, extracted and indexed as page-addressable, title-aware passages in `data/candidates/papers_verified_gaps.db`, copied from the shipped database. ONB-MACF added **98 chunks** and OneSearch **111 chunks**, each with a 384-byte vector. SQL readback confirmed the counts and vector lengths. The candidate now contains **2,237 papers and 195,019 chunks**. WinStat remains metadata-only. Preprints may differ from later journal versions. Public sample reference answers are never ingested as evidence. These two papers repair specific source gaps; they are not evidence that our proposed RAG changes improve accuracy.

**Crucial deployment issue:** Atlas, the candidate index and the scored submission are separate. The scored V53 configuration uses `ARXIV_K=0`, disabling bundled passage injection. More downloaded papers cannot repair its answers unless a controlled retrieval policy actually selects them. Bundled terms can still affect acronym expansion.

## 14. Revised optimization problem and proposed changes

Optimize paired answer correctness under a fixed model, one generation call, a fixed evidence budget, a 300-token instruction ceiling and a 2,048-token answer ceiling. Record latency and empty/error outputs. Use domain-specific results; a QASA-only win cannot establish a DONES gain. A local judge is a noisy proxy and must pass calibration. Reserve source-disjoint validation and final questions; public samples are diagnostics, not a blind test.

| Priority | Change and code target | Falsifiable test | Downside / contrary evidence |
|---|---|---|---|
| 1 | Passage cap 24 in `submission/main.py` | More correct paired answers than cap 10 with identical prompt and budget | Retrieval gain may not survive generation; one observed evidence loss |
| 2 | Exact paper identity before bundled retrieval | Named-paper questions retrieve supporting passages from the right version | Acronyms are ambiguous; forced identity can exclude cross-paper evidence |
| 3 | Selective supplemental KB retrieval | Compare corpus-only, always-on and identity-matched supplementation separately on public AI and DONES | Prior general KB mixing did not improve QASA; extra evidence displaces supplied corpus |
| 4 | Evidence coverage by requested answer part | Identify missing requested comparisons before changing the instruction | Coverage labels need passage inspection; automatic labels can hallucinate |
| 5 | Table/equation-aware extraction for diagnosed misses | Recover the exact numeric fact with units and row/column provenance | More extraction work; unrelated numbers can look like support |
| 6 | Short prompt mutations: paper match, conditions, coverage, fact checking | Paired answer gains with retrieval frozen | V53 already showed that local prompt gains can reverse on the competition |

**My proposed addition:** maintain an evidence record per requested point: source identity/version, page, excerpt, conditions, independent-source count and conflicts. Deduplicate exact overlapping excerpts; distinguish multiple passages from one paper from independent corroboration. Use these fields to select evidence, not to invent a confidence percentage or repeat the same context. True contradictions require comparable conditions. The existing outline formatter does only limited exact-overlap deduplication; this fuller evidence record is a proposal, not an implemented reasoning capability.

The optimizer now consumes the report's structured policy below and records the complete report hash. It first tests the retrieval-cap change, freezes the chosen setting, then tests prompt mutations. This is an explicit evidence-informed search policy, not an LLM independently verifying the report. Full-text acquisition and selective KB routing remain separate experiments, avoiding a bundle where gains cannot be attributed. Local selection never automatically packages or promotes a submission. The budget is at most 84 answer generations; judging is additional. The four-question screen and six-question validation are small exploratory sets, with eight source-disjoint final questions: even a win remains uncertain and QASA-specific.

The old four-way pilot was stopped after saving an answer that took approximately 1,035 seconds for 274 tokens. Concurrent indexing failed from insufficient Windows virtual memory, then succeeded after stopping the pilot and unloading its model. This is a practical runtime limitation. The revised optimizer has been prepared from this report; its full answer search has not been run and no winner is claimed.

### Machine-readable search policy

<!-- optimizer-policy:start -->
```json
{
  "schema_version": 2,
  "competition_best": {"artifact": "submission_v51_fill_window.zip", "score": 55.240, "exact_artifact_available": false},
  "scored_control": {"artifact": "submission_qasa_deadline_v53_source.zip", "score": 53.810},
  "retrieval_caps": [10, 24],
  "prompt_mutations": ["paper_match", "conditions", "coverage", "fact_check"],
  "max_prompt_tokens": 300,
  "max_new_tokens": 2048,
  "max_answer_generations": 84,
  "automatic_submission_promotion": false,
  "candidate_index": "data/candidates/papers_verified_gaps.db",
  "supplemental_kb_in_prompt_search": false,
  "pending_experiments": ["selective KB: public AI and DONES separately", "paper identity and version matching", "numeric table extraction", "condition-aware evidence records"],
  "rejected_inferences": ["evidence recall equals answer accuracy", "publication count equals coverage", "small local prompt win establishes competition gain", "repetition equals independent corroboration"]
}
```
<!-- optimizer-policy:end -->

## Evidence and reproducibility index

- [Detailed chronological research notes](results/research_notes.md)
- [Submission decision and paired statistics](results/qasa_submission_decision_20261011.md)
- [Four-way local answer report](results/lean_prompt_ab_remote25/e2e_report.json)
- [Paired analysis](results/lean_prompt_ab_remote25/paired_ab_analysis_25.json)
- [200-question KB comparison](results/lean_retrieval_eval_200.json)
- [Reranking evidence comparison](results/qasa_recall.json)
- [Active overlap experiment](results/qasa_active_overlap_ab.json)
- [Genetic/reflective small-run summary](results/gepa_local_active_small/summary.json)
- [Live passage-limit experiment](results/lean_passage_cap_eval.json)
- [Saved score-field inventory](results/score_inventory_20261011/all_numeric_scores.csv)
- [Evidence-outline design and limitations](results/evidence_outline_candidate_20261011.md)
- [Cleanup record and retained theory](results/artifact_cleanup_20261011/README.md)

The score inventory is a mechanical record of score-like fields, including per-question and calibration values. It is not a list of independent experiments or a valid combined leaderboard. One unrelated Atlas scope-check JSON had a text-encoding read error, recorded alongside the inventory.
