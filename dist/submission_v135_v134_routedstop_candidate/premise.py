"""Premise verification without a model: does the evidence describe the questioned item with an opposite modifier?

The requirement list marks premise terms such as "on-line Nitrogen trap" (modifier + head noun). This looks in the
retrieved passages for the same head noun (within a few words) carrying the opposite modifier ("off-line trap").
A conflict is returned as a short note the answer step can use: "The evidence describes the nitrogen trap as
off-line, not on-line." Semantic false premises ("the paper uses Gemini to evaluate ...") need the LLM; this only
catches the attribute-swap kind, which is common in DONES design questions.

    python optimizer/premise.py
"""
import re

OPPOSITES = [('on-line', 'off-line'), ('online', 'offline'), ('primary', 'secondary'), ('upstream', 'downstream'), ('inside', 'outside'),
             ('horizontal', 'vertical'), ('hot', 'cold'), ('active', 'passive'), ('internal', 'external'), ('inner', 'outer'),
             ('open', 'closed'), ('continuous', 'pulsed'), ('superconducting', 'normal-conducting'), ('room-temperature', 'cryogenic'),
             ('enabled', 'disabled')]
# Dropped after measuring false alarms on 432 questions: higher/lower, first/second, single/multiple, static/dynamic, linear/nonlinear,
# upper/lower, before/after, increase/decrease (comparison wording and fixed terms such as 'lower bound').
_OPP = {}
for a, b in OPPOSITES:
    _OPP.setdefault(a, set()).add(b)
    _OPP.setdefault(b, set()).add(a)
_STOP = {'the', 'a', 'an', 'in', 'of', 'for', 'to', 'at', 'on', 'is', 'are', 'and', 'or'}


def premise_terms(question):
    """(modifier, head words) pairs: an opposable modifier followed by up to three words naming the item."""
    out = []
    low = question.lower().replace('on line', 'on-line').replace('off line', 'off-line')
    for m in re.finditer(r'\b(' + '|'.join(re.escape(k) for k in sorted(_OPP, key=len, reverse=True)) + r')\s+((?:[a-z][\w\-]*\s*){1,3})', low):
        head = [w for w in m.group(2).split() if w not in _STOP][:3]
        if head:
            out.append((m.group(1), head))
    return out


def conflicts(question, passages, window=6):
    """[(modifier asked, opposite found, item, evidence snippet)] where the evidence uses the opposite modifier for the item."""
    found = []
    qlow = question.lower().replace('on line', 'on-line').replace('off line', 'off-line')
    blob = ' '.join(passages).lower()
    for modifier, head in premise_terms(question):
        if any(re.search(r'\b' + re.escape(o) + r'\b', qlow) for o in _OPP[modifier]):
            continue   # the question names both sides: a comparison, not an assumption
        noun = head[-1].rstrip('s')
        if re.search(r'\b' + re.escape(modifier) + r'\b(?:\W+\w+){0,2}?\W+' + re.escape(noun) + r's?\b', blob):
            continue   # the evidence attaches the questioned modifier to the same item: the premise is attested
        for text in passages:
            low = text.lower().replace('on line', 'on-line').replace('off line', 'off-line')
            for opposite in _OPP[modifier]:
                # opposite modifier within `window` words before the noun, or 'noun ... is (an) opposite'
                # attribution only: 'off-line (nitrogen) trap' (at most two words between) or 'trap is (an) off-line ...'
                pattern = (r'\b' + re.escape(opposite) + r'\b(?:\W+\w+){0,2}?\W+' + re.escape(noun) + r's?\b'
                           r'|\b' + re.escape(noun) + r's?\W+(?:is|are|was|were|being)\W+(?:(?:a|an|the|always|only)\W+)?' + re.escape(opposite) + r'\b')
                m = re.search(pattern, low)
                if m and not re.search(r'\b' + re.escape(modifier) + r'\b', low[max(0, m.start() - 40):m.end() + 40]):
                    s = max(0, m.start() - 80)
                    found.append((modifier, opposite, ' '.join(head), ' '.join(text[s:m.end() + 80].split())))
                    break
    return found


def note(found):
    if not found:
        return ''
    modifier, opposite, item, _ = found[0]
    return f'Check the premise: the evidence describes the {item} as {opposite}, not {modifier}.'


if __name__ == '__main__':
    q = 'What is the temperature of the on-line Nitrogen trap in IFMIF-DONES?'
    passages = ['Control corrosion and erosion sources on structural components, such as oxygen (O), carbon (C), and nitrogen (N), '
                'while the projected N trap is an off-line trap that is incorporated in the Dump tank of the Primary Li loop.',
                'Nitrogen are trapped mainly in the nitrogen hot trap operated at 600 °C or higher.']
    print(premise_terms(q))
    f = conflicts(q, passages)
    print(f)
    print(note(f))
