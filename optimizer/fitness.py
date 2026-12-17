"""Answer scoring: semantic similarity + ROUGE-L + token F1 (all available in the challenge env)."""

import re
from collections import Counter

import numpy as np
from rouge_score import rouge_scorer

_rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())


def token_f1(pred: str, gold: str) -> float:
    p, g = _tokens(pred), _tokens(gold)
    common = sum((Counter(p) & Counter(g)).values())
    if not p or not g or not common:
        return 0.0
    precision, recall = common / len(p), common / len(g)
    return 2 * precision * recall / (precision + recall)


def score_answers(preds: list[str], golds: list[str], embed) -> list[float]:
    """Per-item score in [0, 1]. `embed` maps a list of texts to L2-normalised vectors."""
    vectors = embed([p or " " for p in preds] + golds)
    sims = np.sum(vectors[: len(preds)] * vectors[len(preds):], axis=1)
    scores = []
    for pred, gold, sim in zip(preds, golds, sims):
        if not pred.strip():
            scores.append(0.0)
            continue
        rouge = _rouge.score(gold, pred)["rougeL"].fmeasure
        scores.append(0.4 * max(0.0, float(sim)) + 0.3 * rouge + 0.3 * token_f1(pred, gold))
    return scores


def prompt_length_penalty(prompt: str, soft_limit_words: int = 350) -> float:
    """Long base prompts eat a small model's context and slow every call; penalise past a soft limit."""
    extra = max(0, len(prompt.split()) - soft_limit_words)
    return 0.02 * extra / 100
