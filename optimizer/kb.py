"""Technique knowledge base: literature (ATLAS searches in results/atlas_kb/papers.json) linked to our failure map and
experiment log, ranked by how much of the measured failure each untried technique targets per unit of cost.

Each card states which failure classes it targets (retrieval, usage, judgement, premise), its expected cost in answer
generations, whether it fits the competition limits (frozen model, offline, 1 h on one H100, server packages only),
the supporting papers, and our own measured outcome when tried. Failure shares come from the strict, leaderboard-
calibrated grading of the public samples (results/atlas_kb/strict_grades_samples.json).

    python optimizer/kb.py                 # ranked untried techniques
    python optimizer/kb.py --all           # every card with its evidence and outcome
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Classes of the 12 strict failures on the public samples (strict_grades_samples.json, failure_reasons_v71).
FAILURES = {'retrieval': 3,     # 08 value absent, 18 and 21 named paper absent locally
            'judgement': 7,     # 01 11 12 13 16 17 23: right source in context, wrong or generic central claim
            'premise': 1,       # 07
            'usage': 1}         # 05 partial

CARDS = [
    dict(name='evidence_first', targets=['judgement', 'usage'], cost=1.2, fits=True,
         idea='Quote the decisive sentences from the named document, then answer following the authors\' argument.',
         papers=['Chain-of-Note (Yu et al. 2023)', 'Refiner: Restructure Retrieval Content Efficiently',
                 'EXIT: Context-Aware Extractive Compression'],
         outcome='strict sample grading 0.53 vs 0.56 current (fixed 01, 07; lost 04, 09, 05) - rejected'),
    dict(name='extractive_compression', targets=['usage', 'judgement'], cost=1.1, fits=True,
         idea='Keep only sentences scored relevant to the question before answering (smaller, denser context).',
         papers=['EXIT', 'ECoRAG: Evidentiality-guided Compression', 'AdaComp', 'RECOMP (Xu et al. 2023)'],
         outcome='half context budget scored lower locally (2026-10-14); sentence-level not tried'),
    dict(name='chain_of_verification', targets=['judgement', 'premise'], cost=2.5, fits=False,
         idea='Draft, generate verification questions, answer them against the context, revise.',
         papers=['Chain-of-Verification Reduces Hallucination in LLMs (Dhuliawala et al. 2024)'],
         outcome='KEEP-or-rewrite variant (one extra prefill): kept 24/25 drafts incl. all wrong ones, rewrote a correct one - rejected',
         note='full CoVe is 2.5x generation; self-verification without external feedback rubber-stamps (Huang et al. 2024)'),
    dict(name='self_consistency', targets=['judgement'], cost=3.0, fits=False,
         idea='Sample several answers, keep the majority/central one.', papers=['Self-Consistency (Wang et al. 2023)'],
         outcome=None, note='3x generation, exceeds the time budget'),
    dict(name='corrective_rag', targets=['retrieval'], cost=1.3, fits=True,
         idea='Judge retrieval quality; re-retrieve or narrow to the named document when weak.',
         papers=['Corrective Retrieval Augmented Generation (Yan et al. 2024)'],
         outcome='named-paper identity matching (V62) is a deterministic form; scored 57.14 = V57'),
    dict(name='query_decomposition', targets=['retrieval'], cost=1.0, fits=True,
         idea='Retrieve separately for each sub-requirement of the question.',
         papers=['DualRAG', 'Decomposing Complex Queries for Tip-of-the-tongue Retrieval'],
         outcome='per-node retrieval: 6 better / 16 worse on 110 dev (rejected)'),
    dict(name='larger_context', targets=['retrieval'], cost=1.05, fits=True,
         idea='Raise the context budget.', papers=['On the Influence of Context Size and Model Choice in RAG Systems', 'LongRAG'],
         outcome='16k budget: 7 better / 10 worse on 110 dev (rejected)'),
    dict(name='passage_order', targets=['usage'], cost=1.0, fits=True,
         idea='Place the strongest evidence at the start/end (lost in the middle).',
         papers=['The Power of Noise: Redefining Retrieval for RAG Systems', 'Lost in the Middle (Liu et al. 2024)'],
         outcome='ordering-only change: 3 better / 7 worse (rejected)'),
    dict(name='llm_listwise_rerank', targets=['retrieval'], cost=1.6, fits=False,
         idea='Let the answer model rerank the top passages.', papers=['RankZephyr', 'FIRST', 'Self-Calibrated Listwise Reranking'],
         outcome=None, note='extra 32B pass per question; little retrieval failure left to fix'),
    dict(name='premise_check', targets=['premise'], cost=1.0, fits=True,
         idea='Flag when the context attributes the opposite property to the item asked about.',
         papers=['RAGTruth', 'QA-RAG: Exploring LLM Reliance on External Knowledge'], outcome='in V70/V71 (fires on 1/503)'),
    dict(name='few_shot_style', targets=['judgement', 'premise'], cost=0.7, fits=True,
         idea='Three worked examples in the reference style in the system prompt (no-download alternative to LoRA).',
         papers=['Language Models are Few-Shot Learners (Brown et al. 2020)'],
         outcome='strict sample grading 0.47 vs 0.56 current, 239 vs 371 tokens - rejected'),
    dict(name='lora_adapter', targets=['judgement', 'usage', 'premise'], cost=1.0, fits=True,
         idea='QLoRA adapter trained on synthetic DONES/AI QA in the reference style; peft 0.21 is on the server.',
         papers=['QLoRA (Dettmers et al. 2023)'], outcome=None,
         note='needs trainable HF weights (64 GB bf16); the Ollama GGUF cannot be trained; user declined download 2026-10-14'),
    dict(name='concise_answers', targets=['judgement'], cost=0.4, fits=True,
         idea='Short answers to match concise references (judge verbosity bias).',
         papers=['Verbosity Bias in Preference Labeling by LLMs', 'Humans or LLMs as the Judge?'],
         outcome='strict grading 0.40 vs 0.56 current on samples; local judge 2 better / 19 worse (rejected)'),
]


def score(card):
    share = sum(FAILURES.get(t, 0) for t in card['targets']) / sum(FAILURES.values())
    return share / card['cost'] if card['fits'] else 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--all', action='store_true')
    args = ap.parse_args()
    papers = json.loads((ROOT / 'results/atlas_kb/papers.json').read_text(encoding='utf-8'))
    titles = [p['t'].lower() for p in papers.values()]
    for c in sorted(CARDS, key=score, reverse=True):
        if not args.all and (c['outcome'] or not c['fits']):
            continue
        found = sum(any(p.split(':')[0].split('(')[0].strip().lower()[:30] in t for t in titles) for p in c['papers'])
        print(f"{score(c):.2f}  {c['name']:24s} targets={','.join(c['targets'])} cost={c['cost']} "
              f"papers_in_atlas={found}/{len(c['papers'])}\n      {c['idea']}"
              + (f"\n      outcome: {c['outcome']}" if c['outcome'] else '') + (f"\n      note: {c['note']}" if c.get('note') else ''))


if __name__ == '__main__':
    main()
