"""LLM-driven genetic operators over base prompts.

Every operator asks an optimiser LLM for a new prompt inside <prompt>...</prompt> tags.
  ballistic  - radical, high-temperature rewrite with a randomly drawn strategy (big jumps)
  reflective - diagnoses failed QA cases and rewrites to fix them (GEPA / ProTeGi style)
  crossover  - merges the strongest ideas of two parents
  research   - applies a technique retrieved from the prompt-engineering paper corpus
  repair     - low-temperature cleanup applied to every child (format, tools, length)
"""

import random
import re

from optimizer.llm import complete

TOOLS_DESC = (
    "DEEP_SEARCH (best-evidence search for the whole question, re-ranked), SEARCH (keyword+semantic search "
    "with automatic acronym expansion), GREP (exact/regex search over full text, returns doc id + line), "
    "GREP_ALL (documents matching all of several patterns), READ (read lines of a document around a match), "
    "DEFINE (dictionary of acronyms/aliases mined from the documents), RELATED (co-occurring terms), "
    "FIND (documents by title or tag), SEARCH_TAG (search within a topic tag), TAGS (list tags). The tool "
    "syntax, a measured playbook and the citation rule are appended automatically, so the base prompt should "
    "teach WHEN and HOW to combine them, not their syntax"
)

TASK = f"""The base prompt is the system prompt for an LLM that answers expert questions about (a) the \
IFMIF-DONES fusion neutron source / particle accelerator and (b) AI research papers. Each question arrives \
with a few retrieved context passages, and the model can use these tools to look up more: {TOOLS_DESC}. \
Questions are factual, comparative, procedural (short calculations), causal or predictive, and some contain \
a false premise that must be corrected. Answers are scored against expert reference answers (semantic \
similarity, ROUGE-L, token F1). Reference answers start with the direct answer and then explain it with the \
exact numbers, units, equations and terms from the documents (typically 60-250 words; calculations show \
the formula and the arithmetic)."""

RULES = """Rules for the new base prompt: plain instructions addressed to the small model; under 300 \
words; no placeholders like {question}; it must stay correct about the tool names above. Small models \
follow short, concrete, imperative instructions best.
Reply with the new base prompt inside <prompt></prompt> tags and nothing else."""

STRATEGIES = [
    "a strict step-by-step procedure (read context -> decide if a tool call is needed -> answer)",
    "an expert persona with a precise answer format (lead with the direct answer, then key numbers)",
    "a checklist the model must silently verify before answering",
    "few-shot style: include one tiny worked example of a good question/answer pair",
    "extreme brevity: the shortest possible prompt that still guides tool use and answer style",
    "a decision rule for when to trust context vs. search again vs. use own knowledge",
    "an answer template that copies exact terminology, units and numbers from the sources",
    "role-play as a facility engineer / AI researcher who answers like a reference manual",
    "contrastive guidance: list what bad answers do and forbid it",
    "a query-rewriting instruction: how to turn the question into good search queries",
    "direct corpus interaction: GREP exact terms/numbers, GREP_ALL to intersect clues, READ around hits to verify",
    "a search-then-verify loop: SEARCH broadly, then GREP the key entity, then READ the matching lines",
]


def _extract(text: str) -> str:
    match = re.search(r"<prompt>(.*?)(?:</prompt>|$)", text, re.DOTALL | re.IGNORECASE)
    prompt = (match.group(1) if match else text).strip()
    return prompt.strip("`").strip()


def ballistic(model: str, parent: str, rng: random.Random, **_) -> str:
    strategy = rng.choice(STRATEGIES)
    return _extract(complete(model, f"""{TASK}

Current base prompt:
<prompt>{parent}</prompt>

Make a BOLD, radical mutation: throw away what does not work and rebuild the prompt around this \
strategy: {strategy}. Be inventive; a large jump is wanted, not a small edit.

{RULES}""", temperature=1.2))


def reflective(model: str, parent: str, failures: list[dict], **_) -> str:
    cases = "\n\n".join(
        f"Question: {f['question']}\nReference answer: {f['gold']}\nModel answer: {f['pred'][:400]}\n"
        f"Tool calls made: {', '.join(f['trace']) or 'none'}\nScore: {f['score']:.2f}"
        for f in failures)
    return _extract(complete(model, f"""{TASK}

Current base prompt:
<prompt>{parent}</prompt>

Here are cases where the model did badly with this prompt:

{cases}

First think about WHY the answers fell short (missing facts? too long? wrong tool use? ignored context?). \
Then write an improved base prompt that fixes those failure patterns in general (do not hard-code \
these specific questions).

{RULES}""", temperature=0.9, max_tokens=1600))


def crossover(model: str, parent: str, other: str, **_) -> str:
    return _extract(complete(model, f"""{TASK}

Two successful base prompts:

<prompt_a>{parent}</prompt_a>

<prompt_b>{other}</prompt_b>

Create a child prompt that combines the strongest instructions of both (recombine, don't just \
concatenate), dropping redundant or conflicting parts.

{RULES}""", temperature=0.8))


def research(model: str, parent: str, technique: str, **_) -> str:
    return _extract(complete(model, f"""{TASK}

Current base prompt:
<prompt>{parent}</prompt>

An excerpt from recent prompt-engineering research:
\"\"\"{technique}\"\"\"

Apply the most useful idea from this research to improve the base prompt for this small model and task.

{RULES}""", temperature=1.0, max_tokens=1600))


def repair(model: str, prompt: str) -> str:
    fixed = _extract(complete(model, f"""{TASK}

Candidate base prompt:
<prompt>{prompt}</prompt>

Repair it with minimal changes: remove any meta-commentary, explanations of the changes, markdown \
fences or placeholders; make sure tools are referred to by their names (DEEP_SEARCH, SEARCH, GREP, GREP_ALL, READ, DEFINE, RELATED, FIND, SEARCH_TAG, TAGS); trim it to under 300 words. If it is already fine, return it unchanged.

{RULES}""", temperature=0.2))
    return fixed if len(fixed) > 40 else prompt


OPERATORS = {"ballistic": ballistic, "reflective": reflective, "crossover": crossover, "research": research}
