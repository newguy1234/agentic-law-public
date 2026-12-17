# Design: evolved harness prompt + learned corpus search

Goal: the best **harness (system) prompt** for a frozen Olmo-3.1-32B answering domain questions
(IFMIF-DONES, AI research) offline, together with the retrieval tools that prompt can drive.

## Components and the state of the art they follow

| Layer | What we do | Based on (SOTA as of 2026) |
|---|---|---|
| First-pass retrieval | Hybrid dense (MiniLM) + BM25 with reciprocal rank fusion; optional cross-encoder rerank, **enabled only if it wins on held-out questions** (`retrieval_config.json`) | Hybrid RRF + cross-encoder reranking is the strongest standard pipeline (e.g. *From BM25 to Corrective RAG*, arXiv:2604.01733: Recall@5 0.695 → 0.816 with reranking) |
| Direct corpus tools | `GREP`, `GREP_ALL` (intersect clues), `READ` (local context), `FIND` | *Direct Corpus Interaction* (arXiv:2605.05242): grep/read beats sparse, dense and reranking retrievers for agentic search |
| Partial-corpus access | Topic tags + keyphrases per paper; tag-filtered search; coarse-to-fine paper → chunk search | RAPTOR (hierarchical retrieval) and GraphRAG (community-level access), built **without LLM summaries** so it is free at evaluation time |
| Learned search policy (`DEEP_SEARCH`) | ~30K-parameter policy + key-term scorer trained with REINFORCE; actions = dense / BM25 / grep / grep_all / tag / coarse-to-fine / expand / stop; reward = gold-evidence rank minus a cost per step | Search-R1 / Search-R1++ (outcome reward, REINFORCE), AutoSearch (learn the minimal sufficient search depth), Adaptive-RAG (route by query complexity) |
| Harness-prompt optimiser | Reflective mutation from failed traces, **GEPA Pareto-front parent selection**, complementary merge crossover, LLM repair | GEPA (ICLR 2026 oral): beats MIPROv2 by ~14% and GRPO by ~10% with far fewer rollouts |
| Operator / LLM scheduling | Discounted-UCB hyper-heuristic over a heterogeneous ensemble of local optimiser LLMs and over operators; stagnation raises exploration and favours under-used LLMs | UCB strategy schedulers in LLM-driven evolutionary design (TIDE, arXiv:2601.21239); selection hyper-heuristics; Promptbreeder / EvoPrompt operators |
| Prompt-engineering knowledge | Optimiser LLMs retrieve techniques from a separate full-text corpus (prompt optimisation, RAG design, RL search agents) | "research" operator grounded in the literature rather than the optimiser's parametric memory |

## What is novel in this combination

1. **Co-design of the prompt and a learned tool.** The harness prompt is evolved *while* a separately
   RL-trained search policy is available as a tool, so evolution discovers when the frozen model should
   delegate search to `DEEP_SEARCH` versus grep/read itself. Prior work optimises either the prompt
   (GEPA) or the search policy/LLM weights (Search-R1), not a prompt over a learned tool.
2. **RL at the tool level instead of the LLM level.** Search-R1-style outcome-reward RL is applied to a
   tiny retrieval policy (CPU-trainable, < 1 MB, offline) rather than to the 32B model, which is frozen.
3. **Heterogeneous optimiser ensemble with bandit credit.** Several different local LLMs act as mutation
   operators; discounted UCB moves offspring slots to whichever LLM currently produces Pareto
   improvements, combined with GEPA's per-question Pareto selection.
4. **Data-level escape from stagnation.** When the best prompt stalls, the public half of the dev set
   rotates to another similar QA corpus (QASPER → SciQ → PubMedQA), which counters prompt overfitting
   to one question style.
5. **Every addition must win on held-out data** (reranker, RL policy, evolved prompt) before it is used
   by the submission.

## Efficiency

- Indexing needs no LLM (tags, hierarchy, embeddings), so `corpus_dir` is processed quickly at evaluation.
- Shipped footprint ~0.4 GB (compressed DB, MiniLM embedder, MiniLM cross-encoder, RL policy).
- Tool outputs are capped (DCI-style context management) to fit the 10k-token context budget.
