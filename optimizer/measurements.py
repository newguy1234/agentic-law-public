"""Measurement records: which entity each stated value describes, from spaCy's dependency parse.

Passage side: every value+unit found by units.py becomes a record (entity, quantity, value, unit), where the entity
is the noun phrase the number attaches to ("the nitrogen hot trap is operated at 600 °C" -> nitrogen hot trap,
temperature, 600 °C). Question side: the asked quantity and the entity it belongs to ("temperature of the on-line
nitrogen trap" -> temperature, on-line nitrogen trap). `match` scores a passage by records of the right quantity
whose entity shares content words with the question's entity.

    python optimizer/measurements.py --demo
    python optimizer/measurements.py --cache results/hh/features results/hh/features_accel    # parse every candidate once
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import units

ROOT = Path(__file__).resolve().parents[1]
QUANTITIES = {k: v for k, v in json.loads((ROOT / 'data/requirements/quantities.json').read_text(encoding='utf-8')).items()
              if not k.startswith('_')}
UNIT_QUANTITY = {}
for _name, _spec in QUANTITIES.items():
    for _u in _spec['units']:
        _c = units.canonical_unit(_u)
        if _c:
            UNIT_QUANTITY.setdefault(_c, _name)
CACHE = ROOT / 'results/hh/measurement_records.json.gz'
_STOP = {'the', 'a', 'an', 'of', 'in', 'on', 'at', 'for', 'to', 'and', 'or', 'its', 'their', 'this', 'that', 'which', 'is', 'are',
         'was', 'were', 'be', 'value', 'values', 'approximately', 'about', 'around', 'nominal', 'typical', 'approximate', 'total'}
_nlp = None


def nlp():
    global _nlp
    if _nlp is None:
        import spacy
        _nlp = spacy.load('en_core_web_sm', disable=['ner', 'lemmatizer'])
    return _nlp


def _phrase(token):
    """Noun phrase around a noun token: its compounds and adjectival modifiers, in order."""
    keep = [t for t in token.subtree if t.i <= token.i and t.dep_ in ('compound', 'amod', 'nmod', 'npadvmod') and t.head == token] + [token]
    left = [t for t in token.lefts if t.dep_ in ('compound', 'amod', 'nmod') or (t.dep_ == 'punct' and t.text == '-')]
    words = sorted(set(keep + left), key=lambda t: t.i)
    return ' '.join(t.text for t in words)


_QUANTITY_WORDS = {w for spec in QUANTITIES.values() for cue in spec['cues'] for w in re.findall(r'[a-z]+', cue)} | {
    'rate', 'value', 'level', 'amount', 'range', 'life', 'half', 'nominal', 'maximum', 'minimum', 'average', 'typical'}


def _is_unit(token):
    return token.text in units._LOOKUP_EXACT or token.text.lower() in units._LOOKUP_LOWER


def _owner(token):
    """Noun the quantity describes, walking up the dependency tree; quantity nouns ('temperature', 'flow rate',
    'half-life') are passed through so the owner is what the quantity belongs to."""
    hops = 0
    fallback = None
    while token is not None and hops < 8:
        hops += 1
        head = token.head
        if token.pos_ in ('NOUN', 'PROPN') and token.dep_ not in ('pobj',) and hops > 1 and not _is_unit(token):
            if token.text.lower() not in _QUANTITY_WORDS:
                return token
            fallback = fallback or token
        if token.dep_ == 'pobj' and head.dep_ == 'prep':
            target = head.head
            if target.pos_ in ('NOUN', 'PROPN') and target.text.lower() not in _QUANTITY_WORDS and not _is_unit(target):
                return target
            if target.pos_ in ('NOUN', 'PROPN'):
                fallback = fallback or target
            token = target
            continue
        if token.pos_ in ('VERB', 'AUX') or token.dep_ in ('attr', 'dobj', 'acomp', 'oprd', 'ROOT'):
            verb = token if token.pos_ in ('VERB', 'AUX') else head
            subjects = [c for c in verb.children if c.dep_ in ('nsubj', 'nsubjpass')]
            for subject in subjects:
                if subject.text.lower() not in _QUANTITY_WORDS:
                    return subject
                # 'the flow rate of the main loop is 97.5 l/s': the owner sits under the quantity subject
                owned = [g for c in subject.children if c.dep_ == 'prep' for g in c.children if g.dep_ == 'pobj']
                if owned:
                    return owned[0]
                fallback = fallback or subject
            if verb.dep_ in ('acl', 'relcl') and verb.head.pos_ in ('NOUN', 'PROPN'):
                return verb.head
            if verb == head and verb.dep_ == 'ROOT':
                return fallback
            token = verb if verb != token else head
            continue
        if head == token:
            return fallback
        token = head
    return fallback


def records(text, doc=None):
    """[(entity phrase, quantity name, value, unit)] for every value+unit in `text`."""
    spans = units.find_quantity_spans(text)
    if not spans:
        return []
    doc = doc or nlp()(text[:20000])
    out = []
    for value, unit, start, end in spans:
        span = doc.char_span(start, end, alignment_mode='expand')
        if span is None:
            continue
        owner = _owner(span.root)
        entity = _phrase(owner) if owner is not None and owner.i not in range(span.start, span.end) else ''
        out.append((entity.lower(), UNIT_QUANTITY.get(unit), value, unit))
    return out


_ASK = re.compile(r'\b(?:what|which|how)\b', re.I)


def question_target(question):
    """(quantity name or None, entity words) the question asks for: the quantity noun and what it belongs to."""
    doc = nlp()(question)
    low = question.lower()
    quantity, cue_end = None, None
    for name, spec in QUANTITIES.items():
        for cue in spec['cues']:
            m = re.search(r'\b' + re.escape(cue) + r'\b', low)
            if m and (quantity is None or len(cue) > len(quantity[1])):
                quantity, cue_end = (name, cue), m.end()
    entity = ''
    if quantity:
        # the noun phrase after 'of/in/for' that follows the quantity cue
        for token in doc:
            if token.idx >= cue_end - 1 and token.dep_ == 'pobj' and token.head.dep_ == 'prep' and token.head.text.lower() in ('of', 'in', 'for', 'at', 'from'):
                entity = _phrase(token)
                break
    if not entity:
        chunks = [c for c in doc.noun_chunks if not _ASK.match(c.text)]
        entity = chunks[-1].text if chunks else ''
    words = {w for w in re.findall(r'[a-z0-9][a-z0-9-]+', entity.lower()) if w not in _STOP}
    return (quantity[0] if quantity else None), words


def match(passage_records, target):
    """Best match of a passage's records to the question target: 1 for the right quantity plus entity overlap."""
    quantity, words = target
    best = 0.0
    for entity, q, value, unit in passage_records:
        if quantity and q == quantity:
            ent = {w for w in re.findall(r'[a-z0-9][a-z0-9-]+', entity) if w not in _STOP}
            overlap = len(ent & words) / len(words) if words else 0.0
            best = max(best, 0.5 + 0.5 * overlap)
    return best


def key(text):
    return hashlib.sha1(text.encode('utf-8', errors='replace')).hexdigest()[:16]


def build_cache(feature_dirs, processes=12):
    """Parse every distinct candidate passage that contains a value+unit, once, with spaCy in parallel."""
    texts = {}
    for d in feature_dirs:
        for path in Path(d).glob('*.json.gz'):
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                r = json.load(handle)
            for p in r['passages'].values():
                if units.find_quantity_spans(p['text'][:20000]):
                    texts.setdefault(key(p['text']), p['text'][:20000])
    keys = list(texts)
    out = {}
    for k, doc in zip(keys, nlp().pipe((texts[k] for k in keys), batch_size=64, n_process=processes)):
        out[k] = records(texts[k], doc)
    with gzip.open(CACHE, 'wt', encoding='utf-8') as handle:
        json.dump(out, handle)
    return len(out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--demo', action='store_true')
    ap.add_argument('--cache', nargs='*')
    args = ap.parse_args()
    if args.demo:
        for text in ['Nitrogen are trapped mainly in the nitrogen hot trap operated at 600 °C or higher.',
                     'The projected N trap is an off-line trap that is incorporated in the Dump tank of the Primary Li loop.',
                     'The lithium mass flow rate on the shell side of HX1 is 49.7 kg/s at a temperature of 250 °C.',
                     'The main loop operates at a nominal flow rate of 97.5 l/s, while the ICS extracts about 2.015 l/s.',
                     'Be-7 has a half-life of 53.22 days.']:
            print(text, '\n  ->', records(text))
        for q in ['What is the temperature of the on-line Nitrogen trap in IFMIF-DONES?',
                  'In the context of IFMIF-DONES, what is the approximate volumetric flow rate in the primary heat exchanger?',
                  'What is the bypass ratio of the ICS Branch of the DONES Li loop?']:
            print(q, '\n  ->', question_target(q))
    if args.cache:
        print('records cached for', build_cache(args.cache), 'passages ->', CACHE)
