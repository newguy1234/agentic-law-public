"""Model-free evidence-sufficiency check (Corrective-RAG-lite): which of the question's key terms are absent from the
selected context? If many are, the caller runs one extra retrieval for the missing terms.

Corrective RAG (Yan et al. 2024) uses a learned evaluator to trigger re-retrieval; here the evaluator is lexical: key
terms = content words, numbers and acronyms of the question (the named paper's title and question words excluded),
matched by a 6-character stem so "calculated"/"calculation" agree.
"""
import re

_STOP = set("""what which when where why how does do did is are was were be been being the a an of for and or in on to
with by from at as this that these those it its their there here into than then also can could would should will may
might must shall about between both each other such only over under more most much many some any all not no yes
paper context study work authors author approach method methods based using used use given according mentioned
described explain describe discuss summarize summarise compare main specific approximately approximate value values
following example examples case cases important role purpose reason reasons difference differences different""".split())


def _stem(w):
    return w.lower()[:6]


def key_terms(question):
    q = re.sub(r"['\"‘“][^'\"’”]{8,240}['\"’”]", " ", question)  # quoted titles
    q = re.sub(r"^\s*(?:in|according to)\s+(?:the\s+)?(?:paper|article|context of)[^,?]*[,.]", " ", q, flags=re.I)
    terms = []
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9\-]*[A-Za-z0-9]|\d+(?:\.\d+)?", q):
        low = tok.lower()
        if low in _STOP:
            continue
        if tok.isdigit() or re.fullmatch(r"\d+\.\d+", tok):
            terms.append(tok)
        elif sum(c.isupper() for c in tok) >= 2 or len(low) >= 4:
            terms.append(tok)
    seen, out = set(), []
    for t in terms:
        k = _stem(t)
        if k not in seen:
            seen.add(k)
            out.append(t)
    return out


def missing_terms(terms, text):
    low = text.lower()
    return [t for t in terms if _stem(t) not in low]


def needs_more(question, text, frac=0.34):
    terms = key_terms(question)
    miss = missing_terms(terms, text)
    return (bool(terms) and len(terms) >= 2 and len(miss) / len(terms) >= frac), miss, terms


if __name__ == '__main__':
    import json
    import sys
    items = json.load(open(sys.argv[1], encoding='utf-8'))
    trig = 0
    for it in items:
        ctx = it['contexts']['candidate']
        need, miss, terms = needs_more(it['question'], ctx)
        trig += need
        if need:
            print(it['id'], 'missing', miss, 'of', terms)
    print(f'{trig}/{len(items)} contexts would trigger re-retrieval')
