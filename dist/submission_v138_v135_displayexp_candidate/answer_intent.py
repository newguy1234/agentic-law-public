"""Question-aware answer guidance: one targeted line added to the answer request, chosen by rules from the question,
plus the label of the document the question names. Model-free, no extra call.

Motivation (reading v71/v84/v88 answers side by side on the public samples, SPIQA test-B and SciDQA, 16 Oct): wrong
answers are fluent summaries that answer a neighbouring question --
  * "why" questions get a general or textbook reason, or the paper's reported results, instead of the reason the
    paper itself gives (samples 11, 16, 17, 21; SciDQA 464, 1384), or a circular restatement (sample 13, SciDQA 2331);
  * "example" questions get a definition (SPIQA 2204.11673_6), "how is X obtained/bounded" gets a value (SciDQA 17);
  * reviewer-style challenges ("is the comparison unfair ...?", "may come from the extra parameters ...") get the
    question's framing accepted or the claim re-asserted, instead of the evidence the authors give (sample 12, SciDQA 467);
  * lists stop at the main items (SPIQA focal-loss question);
  * mechanisms are borrowed from other papers in the context (sample 16, sample 23).
"""
import re

_WHY = re.compile(r"\b(why|what (?:is|was|are|were) the (?:main )?(?:reason|rationale|intu?ition|idea|goal|motivation|purpose|benefit|advantage)s?|"
                  r"what (?:explains|causes|drives)|how come|what makes)\b", re.I)
# only when an example is asked for -- not "for example, ..." inside a reviewer's argument (SciDQA 2326 misfired)
_EXAMPLE = re.compile(r"\b(?:an|the|some|any) examples? (?:of|for|in|that)\b|\b(?:give|provide|name|show|cite)\b[^?.]{0,30}\bexamples?\b|"
                      r"\bwhat (?:is|are|was|were) (?:the |an |some )?examples?\b", re.I)
_HOW_OBTAINED = re.compile(r"\bhow (?:is|are|was|were|do|does|did)\b.*\b(calculated|computed|derived|defined|determined|obtained|"
                           r"estimated|measured|chosen|selected|set|bounded|evaluated|compared)\b|\b(upper|lower|outer) bounds?\b", re.I)
_LIST = re.compile(r"\b(what|which) (?:are|were) (?:the |some )?(?:other |different |main |key |common )?[\w\s\-]{0,40}?"
                   r"(loss(?:es| functions)?|methods|metrics|datasets|baselines|components|steps|stages|challenges|"
                   r"techniques|approaches|differences|modules|parameters|features|tasks)\b|\blist\b", re.I)
_CHALLENGE = re.compile(r"^\s*(is|are|isn't|aren't|does|do|doesn't|should|shouldn't|would|could|can|wouldn't)\b.*"
                        r"\b(unfair|fair|justified|valid|necessary|sufficient|enough|limitation|overclaim|should .* (?:be )?(?:included|added|compared)|"
                        r"instead of|rather than|really|truly|actually|only because|come from|due to)\b", re.I | re.S)
_DOUBT = re.compile(r"\b(may|might|could) (?:come|stem|be due|result) from\b|\bhow can (?:we|you|one) (?:say|claim|be sure)\b|"
                    r"\bis it (?:possible|fair) that\b|\bI (?:feel|think|wonder|am not (?:sure|convinced))\b|\bto what extent\b|"
                    r"\bnot (?:comparable|convincing|clear whether)\b|\bit would be (?:good|helpful|nice|better)\b|"
                    r"\bwhy (?:not|don't|didn't|doesn't)\b|\bthe authors (?:claim|argue)\b.*\bbut\b", re.I | re.S)

_COMPUTE = re.compile(r"\bwhat (?:will|would|should) be (?:the )?(?:[\w\-]+ ){0,3}?(?:volumen?|area|mass|ratio|rate|constant|"
                      r"time|energy|power|number|total|fraction|dose|activity|flux|density|length|size)\b|\b(?:calculate|compute)\b|"
                      r"\bif we (?:round|assume|take|use)\b|\bhow (?:much|many|long)\b.*\b(?:would|will|if)\b", re.I)

NOTES = {
    'compute': "If the value asked for is not stated directly, compute it from the values the context gives and show the "
               "arithmetic in one line (formula, numbers with units, result).",
    'why': "This asks why: give the reason the source itself states (its own argument, mechanism or evidence, in its "
           "terms), not a general explanation, not only the results it reports, and not a restatement of the question.",
    'example': "This asks for an example: give the concrete example(s) the source uses, by name, not only a definition.",
    'how': "This asks how something is obtained: describe the method or procedure the source uses, then the value if given.",
    'list': "This asks for several items: name every one the context gives, including those mentioned only briefly.",
    'challenge': "This questions the work: answer as the authors would, with what the source does or shows that bears on "
                 "the point (ablations, controls, comparisons, design reasons), then the verdict.",
}


def intent(question: str) -> str | None:
    q = ' '.join(question.split())
    # drop a leading "In the paper 'X', " / "In ONB-MACF, " / "According to ..., " so the question word comes first
    q_core = re.sub(r"^\s*(?:in|according to|considering|given)\b[^?]{0,250}?[,.]\s+(?=\S)", "", q, count=1, flags=re.I)
    if _CHALLENGE.search(q_core) or _DOUBT.search(q_core):
        return 'challenge'
    if _COMPUTE.search(q_core):
        return 'compute'
    if _EXAMPLE.search(q_core):
        return 'example'
    if _HOW_OBTAINED.search(q_core):
        return 'how'
    if _WHY.search(q_core):
        return 'why'
    if _LIST.search(q_core):
        return 'list'
    return None


_ASKS = re.compile(r"\b(and (?:how|why|what|which|when|where)|as well as|summari[sz]e|describe|compare|comparison|"
                   r"differences?|discuss|in detail|what are (?:some|the) .{0,40}\band\b)\b", re.I)


def demand(question: str) -> int:
    """How many things the question asks for (question marks + extra asks), 1 for a simple question."""
    q = ' '.join(question.split())
    core = re.sub(r"^\s*(?:in|according to|considering|given)\b[^?]{0,250}?[,.]\s+(?=\S)", "", q, count=1, flags=re.I)
    return max(1, core.count('?')) + len(_ASKS.findall(core))


_VISUAL = re.compile(r"\b(fig(?:ure)?s?\.?|graph|plot|curve|chart|diagram|table|map)\b", re.I)
EXTRA_WORDS = dict(part=45, compute=40, visual=30, list=60, explain=25)


def length_budget(question: str, words: int = 100, tokens: int = 160, max_words: int = 250) -> tuple[int, int]:
    """Additive answer budget: a plain one-part question keeps the short budget (100 words / 160 tokens, measured
    without loss); each component the question asks for adds words -- every extra asked part, a calculation to show,
    a figure/table to read, a list, an explanation (why/how/challenge/example). Reference answers of multi-part and list
    questions are 3-5x longer (median 200-250 words vs 44 for plain ones, 245 dev questions) and a fixed 160-token cap
    cut such answers mid-list (sample_23). Tokens follow at ~1.6 per requested word (the model's measured ratio)."""
    kind = intent(question)
    w = words + EXTRA_WORDS['part'] * (demand(question) - 1)
    if kind == 'compute':
        w += EXTRA_WORDS['compute']
    if _VISUAL.search(question):
        w += EXTRA_WORDS['visual']
    if kind == 'list':
        w += EXTRA_WORDS['list']
    if kind in ('why', 'how', 'challenge', 'example'):
        w += EXTRA_WORDS['explain']
    w = min(max_words, w)
    return w, (tokens if w == words else min(420, round(w * 1.6)))


_NAMED = re.compile(r"(?:paper|article|work)\s*(?:titled|entitled|called)?\s*['\"‘“]([^'\"’”]{8,240})['\"’”]", re.I)
_HEADER = re.compile(r"^\[(D\d+)\]\s*(.+)$", re.M)


def _key(s):
    return re.sub(r'[^a-z0-9]', '', s.lower())


def target_document(question: str, context: str) -> str | None:
    """'[D12] Title' when the question names a paper whose passages are in the context."""
    m = _NAMED.search(question)
    if not m:
        return None
    want = _key(m.group(1))[:60]
    if len(want) < 12:
        return None
    for label, title in _HEADER.findall(context):
        k = _key(title)
        if k and (want[:40] in k or k[:40] in want):
            return f"[{label}] {title.strip()[:160]}"
    return None


def guidance(question: str, context: str) -> str:
    lines = []
    doc = target_document(question, context)
    if doc:
        lines.append(f"The question is about {doc}: answer from that document; use other documents only for what it lacks.")
    kind = intent(question)
    if kind:
        lines.append(NOTES[kind])
    return '\n'.join(lines)


if __name__ == '__main__':
    import json
    import sys
    from collections import Counter
    qs = []
    for f in sys.argv[1:]:
        qs += json.load(open(f, encoding='utf-8'))
    c = Counter(intent(q['question']) for q in qs)
    print(dict(c))
    for q in qs[:40]:
        print(f"{str(intent(q['question'])):9s} | {' '.join(q['question'].split())[:130]}")
