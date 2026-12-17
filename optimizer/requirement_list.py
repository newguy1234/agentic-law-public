"""Requirement list for one question, built before any retrieval: what a complete, correct answer must contain.

Uses only resources that ship with the package or are in the competition's fixed environment (regular expressions,
the learned cue database `data/requirements/requirements.sqlite`, the quantity ontology `quantities.json`).

    python optimizer/requirement_list.py "What is the temperature of the on-line Nitrogen trap in IFMIF-DONES?"
    python optimizer/requirement_list.py --audit        # measure each component against reference answers
"""
import argparse
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from requirements import DB_PATH, load_predictor, reference_forms, _clean

QUANTITIES = {k: v for k, v in json.loads((DB_PATH.parent / 'quantities.json').read_text(encoding='utf-8')).items()
              if not k.startswith('_')}
_TYPES = [  # official question types, first match wins (from the project's routing table, extended)
    ('comparative', r'\b(compare|compared|comparing|comparison|differ|difference|differences|versus|vs\.?|contrast|rather than|whereas|better than|advantage)\b'),
    ('procedural', r'\b(calculate|compute|estimate|how (is|are|was|were) [^?]{0,60}(calculated|computed|derived|measured|determined|obtained)|how many|how much|what would be the|round(ed|ing)?|derive|formula|equation|define it mathematically|steps?)\b'),
    ('predictive', r'\b(if (we|the|a|an)|what would|would (it|the|this)|predict|expected to|what happens|suppose|in the case|could (it|the|this))\b'),
    ('causal', r'\b(why|how (do|does|did|can)|reason|cause[sd]?|purpose|role of|explain|mechanism|lead to|result in)\b'),
]
_FOCUS = re.compile(r"\b(?:what|which)\s+(?:is|are|was|were|would be|will be)\s+(?:the\s+)?(?:approximate\s+|typical\s+|main\s+|nominal\s+|maximum\s+|minimum\s+|total\s+)?"
                    r"([a-z][\w\- ]{2,60}?)\s+(?:of|in|for|at|used|that|when|between|on|to)\b", re.I)
_CONDITION = re.compile(r"(\$?[A-Za-z]\s*=\s*\d[\d.,]*\$?|\d[\d.,]*\s*(?:°\s?C|K\b|MeV|keV|GeV|mA|MW|kW|%|m\b|mm\b|days?\b|years?\b|hours?\b|l/s|L/s))")
_ENTITY = re.compile(r"\b(?:[A-Z]{2,}[A-Za-z0-9\-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9\-]*|[A-Z][a-z]+-\d+)\b")
_PREMISE = re.compile(r"\b((?:on-line|online|off-line|offline|primary|secondary|main|auxiliary|upstream|downstream|first|second|third|"
                      r"new|other|another|second-stage|final)\s+[A-Za-z][\w\-]*(?:\s+[A-Za-z][\w\-]*){0,2})", re.I)
_NAMED = re.compile(r"\b(?:in|according to|from)\s+(?:the\s+)?(?:paper|article|work|study)\b|[\"'“‘][^\"'”’]{12,}[\"'”’]", re.I)
_DONES = re.compile(r"\b(ifmif|dones|eveda|lipac|lithium|li loop|deuteron\w*|neutron\w*|tritium|be-?7|irradiation|test cell|target assembly|"
                    r"remote handling|accelerator\w*|beam\w*|linac|rfq|plasma|synchrotron|shielding|dpa|heat exchanger|cold trap|hot trap)\b", re.I)


def quantity(question):
    """Most specific quantity whose cue appears in the question (longest cue wins)."""
    q = question.lower()
    best = None
    for name, spec in QUANTITIES.items():
        for cue in spec['cues']:
            if re.search(r'\b' + re.escape(cue.lower()) + r'\b', q) and (best is None or len(cue) > best[1]):
                best = (name, len(cue))
    return best[0] if best else None


def parts(question):
    """Sub-questions: separate question marks, or a coordinated second request ('... and what/how/why ...')."""
    pieces = [p.strip() for p in re.split(r'\?\s+(?=[A-Z])', question.strip()) if p.strip()]
    out = []
    for piece in pieces:
        out.extend(s.strip() for s in re.split(r',?\s+and\s+(?=(?:what|how|why|which|when|where|is|are|does|do)\b)', piece, flags=re.I) if s.strip())
    return out


def requirement_list(question, predictor=None):
    predictor = predictor or load_predictor()
    q = ' '.join(question.split())
    qtype = next((name for name, pattern in _TYPES if re.search(pattern, q, re.I)), 'factual')
    forms = predictor.scores(q)
    focus = _FOCUS.search(q)
    qty = quantity(q)
    return dict(
        domain='DONES' if _DONES.search(q) else 'AI',
        type=qtype,
        parts=parts(q),
        focus=focus.group(1).strip() if focus else None,
        quantity=qty,
        units=QUANTITIES[qty]['units'] if qty else [],
        needs_value=bool(qty and QUANTITIES[qty]['units']) or forms['value_unit'] >= 0.3 or forms['calculation'] >= 0.35,
        needs_calculation=qtype == 'procedural' and bool(re.search(r'calculat|compute|estimate|what would be|round', q, re.I)) or forms['calculation'] >= 0.5,
        needs_comparison=qtype == 'comparative',
        needs_mechanism=qtype == 'causal' or forms['mechanism'] >= 0.45,
        yes_no=bool(re.match(r'\s*(?:is|are|does|do|can|could|would|should|was|were|has|have)\b', q, re.I)) or forms['yes_no'] >= 0.4,
        conditions=_CONDITION.findall(q),
        entities=sorted(set(_ENTITY.findall(q))),
        named_paper=bool(_NAMED.search(q)),
        premise_terms=[m.strip() for m in _PREMISE.findall(q)],
        forms={k: round(v, 2) for k, v in forms.items()},
    )


def audit():
    """Score each component against what the reference answers contain, per benchmark source."""
    con = sqlite3.connect(DB_PATH)
    rows = list(con.execute('SELECT id, source, qtype, question, reference FROM questions'))
    predictor = load_predictor()
    report = {}
    for qid, source, qtype, question, reference in rows:
        r = report.setdefault(source, dict(n=0, quantity=0, quantity_unit_in_reference=0, value_q=0, value_q_ref_has_value=0,
                                           ref_value=0, ref_value_flagged=0, typed=0, type_correct=0, yesno_q=0, yesno_ref=0))
        req = requirement_list(question, predictor)
        forms = reference_forms(reference)
        ref = _clean(reference)[:600]
        r['n'] += 1
        if req['quantity'] and req['units']:
            r['quantity'] += 1
            r['quantity_unit_in_reference'] += any(re.search(r'\d\s*' + re.escape(u) + r'(?![A-Za-z])', ref) for u in req['units'])
        if req['needs_value']:
            r['value_q'] += 1
            r['value_q_ref_has_value'] += 'value_unit' in forms or 'number' in forms
        if 'value_unit' in forms:
            r['ref_value'] += 1
            r['ref_value_flagged'] += req['needs_value']
        if qtype and qtype.lower() in {'factual', 'comparative', 'procedural', 'causal', 'predictive'}:
            r['typed'] += 1
            r['type_correct'] += req['type'] == qtype.lower()
        if req['yes_no']:
            r['yesno_q'] += 1
            r['yesno_ref'] += 'yes_no' in forms
    out = {}
    for source, r in report.items():
        div = lambda a, b: round(r[a] / r[b], 3) if r[b] else None
        out[source] = dict(n=r['n'],
                           quantity_detected=r['quantity'], quantity_unit_found_in_reference=div('quantity_unit_in_reference', 'quantity'),
                           value_flag_precision=div('value_q_ref_has_value', 'value_q'), value_flag_recall=div('ref_value_flagged', 'ref_value'),
                           type_accuracy=div('type_correct', 'typed'), typed=r['typed'],
                           yesno_precision=div('yesno_ref', 'yesno_q'))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('question', nargs='?')
    ap.add_argument('--audit', action='store_true')
    args = ap.parse_args()
    if args.question:
        print(json.dumps(requirement_list(args.question), indent=1, ensure_ascii=False))
    if args.audit:
        print(json.dumps(audit(), indent=1))
