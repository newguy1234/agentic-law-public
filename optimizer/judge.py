"""LLM-judge scoring: the challenge grades answers with an LLM judge, so the prompt search should too.

A reference-guided rubric (correctness and completeness against the reference answer) keeps the judge
anchored to facts rather than to its own taste, which limits self-preference when the judge is the same
model that answered. Each verdict also carries a one-line reason, used as reflection feedback.
"""

import re

from optimizer.fitness import score_answers
from optimizer.llm import complete

RUBRIC = """You are grading an answer to a question about scientific documents, using a reference answer.

Question:
{question}

Reference answer:
{gold}

Candidate answer:
{pred}

Grade the candidate on:
- correctness: its facts (numbers, units, names, mechanisms, conclusions) agree with the reference;
- completeness: it covers the key points of the reference;
- no contradictions of the reference and no invented specifics.
Extra correct detail is fine. Ignore citation markers like [D12], the Sources list, length and style.
Reply with one or two sentences saying what is missing or wrong (or that it is complete), then a final
line exactly: SCORE: <integer 0-10>"""

_SCORE = re.compile(r"SCORE\s*[:=]\s*(\d+(?:\.\d+)?)", re.I)


class Judge:
    def __init__(self, model: str, weight: float = 0.9, max_tokens: int = 120):
        """score = weight * judge + (1 - weight) * semantic similarity (a small, smooth tie-breaker)."""
        self.model, self.weight, self.max_tokens = model, weight, max_tokens
        self.cache: dict[tuple, tuple[float, str]] = {}

    def verdict(self, question: str, pred: str, gold: str) -> tuple[float, str]:
        key = (question, pred, gold)
        if key in self.cache:
            return self.cache[key]
        if not pred.strip():
            return 0.0, "empty answer"
        reply = complete(self.model, RUBRIC.format(question=question, gold=gold[:2500], pred=pred[:3000]),
                         temperature=0.0, max_tokens=self.max_tokens)
        m = _SCORE.findall(reply or "")
        if not m:  # unparseable verdict: fall back to the lexical/semantic score
            return None, (reply or "").strip()[:300]
        score = min(10.0, float(m[-1])) / 10
        reason = _SCORE.sub("", reply).strip().replace("\n", " ")[:300]
        self.cache[key] = (score, reason)
        return score, reason

    def score(self, questions: list[str], preds: list[str], golds: list[str], embed) -> tuple[list[float], list[str]]:
        lexical = score_answers(preds, golds, embed)
        vectors = embed([p or " " for p in preds] + golds)
        sims = [max(0.0, float((vectors[i] * vectors[len(preds) + i]).sum())) for i in range(len(preds))]
        scores, reasons = [], []
        for q, p, g, lex, sim in zip(questions, preds, golds, lexical, sims):
            j, why = self.verdict(q, p, g)
            if j is None:
                scores.append(lex)
                reasons.append("judge unparseable; lexical score used")
            else:
                scores.append(self.weight * j + (1 - self.weight) * sim if p.strip() else 0.0)
                reasons.append(why)
        return scores, reasons
