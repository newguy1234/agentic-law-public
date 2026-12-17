"""Question requirement analysis: what a question needs before anything is retrieved or generated.

Builds `data/requirements/requirements.sqlite` from every labelled question-answer set in the repo:

  questions  one row per question: source, domain, official type (if labelled), the answer FORMS its reference
             answer actually takes (derived by rules below), and the forms predicted from the question alone.
  cues       question n-grams and wh-patterns with, for each form, how often a question containing the cue had a
             reference of that form (support, hits, precision, lift over the base rate). Learned, not hand-set.

Forms (a reference can have several):
  value_unit   a number with a physical/engineering unit or percent      ("98 L/s", "500-600 °C")
  number       any numeric value, including counts and dimensionless results
  calculation  the reference derives a value (equation sign, "≈", "therefore", worked steps)
  entity       names a specific method/component/benchmark/material (acronym or capitalised name in the core)
  comparison   contrasts two or more items ("whereas", "while", "than", "unlike", "both")
  mechanism    gives a cause or mechanism ("because", "due to", "leads to", "allows", "so that")
  steps        an ordered procedure or list (enumerations, "first ... then")
  yes_no       opens with a yes/no verdict
  negation     says the premise is wrong ("there is no", "not", "does not exist")

Prediction for a new question uses the learned cues as naive-Bayes log-odds per form, with a train/test split by
source dataset reported by `python optimizer/requirements.py --build`.
"""
import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import re
import sqlite3

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / 'data/requirements/requirements.sqlite'
FORMS = ('value_unit', 'number', 'calculation', 'entity', 'comparison', 'mechanism', 'steps', 'yes_no', 'negation')

_UNIT = (r'(?:%|percent|°\s?[CF]|K\b|[kMGT]?eV|[kMG]?W\b|[kM]?V\b|[mµu]?A\b|[kMG]?Hz|[mµun]?m\b|cm\b|km\b|[mµunpf]?s\b|'
         r'min\b|h\b|hours?\b|days?\b|years?\b|[mµ]?Sv(?:/h)?|Gy\b|dpa\b|[kM]?Pa\b|bar\b|kg\b|g\b|t\b|[lL]/s|m3|m\^3|m/s|'
         r'wppm|ppm|T\b|mrad|Bq|barns?\b|n/cm|neutrons?\b|tonnes?|liters?|litres?|°)')
_VALUE_UNIT = re.compile(r'\d[\d.,]*\s*(?:–|-|to|±)?\s*\d*[\d.,]*\s*(?:×\s*10\^?[-−]?\d+\s*)?' + _UNIT)
_NUMBER = re.compile(r'(?<![A-Za-z])\d+(?:[.,]\d+)?')
_CALC = re.compile(r'(=|≈|\\approx|therefore|thus,? the|we get|gives|calculat|\\frac|×|\*)', re.I)
_ENTITY = re.compile(r'\b(?:[A-Z]{2,}[A-Za-z0-9-]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)\b')
_COMPARE = re.compile(r'\b(whereas|while|than|unlike|in contrast|compared|both|differ\w*|instead of|rather than|versus|vs\.?)\b', re.I)
_MECH = re.compile(r'\b(because|due to|leads? to|led to|allows?|enables?|so that|as a result|caus\w+|since|which means|in order to|prevents?|reduc\w+)\b', re.I)
_STEPS = re.compile(r'(^|\n)\s*(?:\d+[.)]|[-*•])\s+\S|\b(first(ly)?\b.*\b(then|second|next)\b)', re.I | re.S)
_YESNO = re.compile(r'^\W*(yes|no)\b', re.I)
_NEG = re.compile(r"\b(there is no|there are no|is not|are not|does not|do not|did not|not an?|no such|isn't|aren't|doesn't|never)\b", re.I)
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_STOP = {'the', 'a', 'an', 'of', 'in', 'on', 'to', 'and', 'for', 'is', 'are', 'was', 'were', 'be', 'by', 'with', 'this',
         'that', 'it', 'its', 'as', 'at', 'from', 'or', 'paper', 'context'}


_CITATION = re.compile(r'\[\d+(?:\s*[,–-]\s*\d+)*\]|\[D\d+\]|\([^()]{0,80}?\b(?:19|20)\d{2}[a-z]?\)|\bet al\.?|\b(?:19|20)\d{2}\b|'
                       r'\b(?:Table|Fig\.?|Figure|Eq\.?|Section|Sec\.)\s*\d+[a-z]?', re.I)


def _clean(reference: str) -> str:
    """Drop citation markers, years and figure/table/section numbers: they are not part of what the answer says."""
    return ' '.join(_CITATION.sub(' ', reference or '').split())


def reference_forms(reference: str) -> set[str]:
    """Forms the reference answer takes. Judged on its first 600 characters: the core of a concise reference,
    and the opening of a long one, where the direct answer sits."""
    text = _clean(reference)
    core = text[:600]
    forms = set()
    if _VALUE_UNIT.search(core):
        forms.add('value_unit')
    if _NUMBER.search(core):
        forms.add('number')
    if _CALC.search(text) and _NUMBER.search(text):
        forms.add('calculation')
    if len(_ENTITY.findall(core)) >= 1:
        forms.add('entity')
    if _COMPARE.search(core):
        forms.add('comparison')
    if _MECH.search(core):
        forms.add('mechanism')
    if _STEPS.search(text):
        forms.add('steps')
    if _YESNO.search(core):
        forms.add('yes_no')
    if _NEG.search(core[:200]):
        forms.add('negation')
    return forms


def question_cues(question: str) -> set[str]:
    """Unigrams to trigrams of the question (stop words kept inside n-grams, dropped as unigrams), the opening
    wh-phrase, and two shape cues. Cue names are prefixed so the table stays readable."""
    q = question.lower()
    words = _WORD.findall(q)
    cues = {f'w:{w}' for w in words if w not in _STOP}
    cues |= {f'b:{a} {b}' for a, b in zip(words, words[1:])}
    cues |= {f't:{a} {b} {c}' for a, b, c in zip(words, words[1:], words[2:])}
    opening = re.match(r'\s*(?:in [^,.?]{0,120}[,.]\s*)?((?:what|which|how|why|when|where|who|is|are|does|do|can|could|would|should|according to)\b(?:\s+\w+){0,2})', q)
    if opening:
        cues.add('open:' + ' '.join(opening.group(1).split()[:2]))
    if _NUMBER.search(question):
        cues.add('shape:has_number')
    if re.search(r'\$|\\[a-z]+|[=^]', question):
        cues.add('shape:has_math')
    return cues


def load_questions():
    """All labelled question/reference pairs available locally, with source and domain."""
    rows = []
    for q in json.loads((ROOT / 'data/qa/challenge_samples.json').read_text(encoding='utf-8')):
        rows.append(dict(id=f"sample_{q['id']:02d}", source='public', domain='DONES' if q['domain'] == 'DONES' else 'AI',
                         qtype=q.get('question_type'), question=q['question'], reference=q['answer']))
    for name, domain in (('synthetic-v2-ai', 'AI'), ('synthetic-v2-dones', 'DONES'), ('synthetic-ifmif-dones', 'DONES')):
        for line in (ROOT / f'data/qa/{name}.jsonl').read_text(encoding='utf-8').splitlines():
            if line.strip():
                q = json.loads(line)
                rows.append(dict(id=q['id'], source=name, domain=domain, qtype=q.get('question_type'),
                                 question=q['question'], reference=q['answer']))
    qasa = json.loads((ROOT / 'data/benchmarks/qasa/testset_answerable_1554_v1.1.json').read_text(encoding='utf-8'))
    for key, q in qasa.items():
        if q.get('composition'):
            rows.append(dict(id=f'qasa_{key}', source='qasa', domain='AI', qtype=None,
                             question=q['question'], reference=q['composition']))
    with open(ROOT / 'data/benchmarks/accel_ir/Accel_IR_expert_core.csv', encoding='utf-8-sig') as handle:
        for n, q in enumerate(csv.DictReader(handle)):
            if q.get('Question') and q.get('Answer'):
                rows.append(dict(id=f'accel_{n}', source='accel_ir', domain='DONES', qtype=(q.get('Question_type') or '').strip() or None,
                                 question=q['Question'], reference=q['Answer']))
    for q in json.loads((ROOT / 'data/benchmarks/expertqa/eng_phys_longform.json').read_text(encoding='utf-8')):
        rows.append(dict(id=f"expertqa_{q['id']}", source='expertqa', domain='AI', qtype=None,
                         question=q['question'], reference=q['answer']))
    seen, unique = set(), []
    for r in rows:
        key = ' '.join(r['question'].lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(r)
    return unique


def learn(rows, min_support=8):
    """Per cue and form: support, hits, precision, lift over the form's base rate (Laplace-smoothed)."""
    base = {f: (sum(f in r['forms'] for r in rows) + 1) / (len(rows) + 2) for f in FORMS}
    support, hits = Counter(), defaultdict(Counter)
    for r in rows:
        for cue in r['cues']:
            support[cue] += 1
            for f in r['forms']:
                hits[cue][f] += 1
    table = []
    for cue, n in support.items():
        if n < min_support:
            continue
        for f in FORMS:
            precision = (hits[cue][f] + base[f] * 2) / (n + 2)
            table.append((cue, f, n, hits[cue][f], precision, precision / base[f]))
    return base, table


class Predictor:
    """Naive-Bayes log-odds per form from the cue table; only cues with |log lift| above a floor contribute."""

    def __init__(self, base, table, floor=0.15):
        self.prior = {f: math.log(p / (1 - p)) for f, p in base.items()}
        self.weight = defaultdict(dict)
        for cue, form, n, h, precision, lift in table:
            p = min(max(precision, 1e-3), 1 - 1e-3)
            w = math.log(p / (1 - p)) - self.prior[form]
            if abs(w) >= floor:
                self.weight[cue][form] = w * n / (n + 20)   # shrink rare cues

    def scores(self, question):
        s = dict(self.prior)
        for cue in question_cues(question):
            for form, w in self.weight.get(cue, {}).items():
                s[form] += w
        return {f: 1 / (1 + math.exp(-v)) for f, v in s.items()}


def evaluate(rows, held_out):
    """Train on the other sources, test on one source: per-form AUC of the predicted probability."""
    train = [r for r in rows if r['source'] != held_out]
    test = [r for r in rows if r['source'] == held_out]
    base, table = learn(train)
    model = Predictor(base, table)
    out = {}
    for f in FORMS:
        pos = [model.scores(r['question'])[f] for r in test if f in r['forms']]
        neg = [model.scores(r['question'])[f] for r in test if f not in r['forms']]
        if len(pos) >= 3 and len(neg) >= 3:
            wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
            out[f] = dict(auc=round(wins / (len(pos) * len(neg)), 3), positives=len(pos), n=len(test))
    return out


def build():
    rows = load_questions()
    for r in rows:
        r['forms'] = reference_forms(r['reference'])
        r['cues'] = question_cues(r['question'])
    base, table = learn(rows)
    model = Predictor(base, table)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.execute('CREATE TABLE questions (id TEXT PRIMARY KEY, source TEXT, domain TEXT, qtype TEXT, question TEXT, '
                'reference TEXT, forms TEXT, predicted TEXT)')
    con.execute('CREATE TABLE cues (cue TEXT, form TEXT, support INTEGER, hits INTEGER, precision REAL, lift REAL)')
    con.execute('CREATE TABLE base_rates (form TEXT PRIMARY KEY, rate REAL)')
    con.executemany('INSERT INTO base_rates VALUES (?,?)', base.items())
    con.executemany('INSERT INTO cues VALUES (?,?,?,?,?,?)', table)
    con.executemany('INSERT INTO questions VALUES (?,?,?,?,?,?,?,?)',
                    [(r['id'], r['source'], r['domain'], r['qtype'], r['question'], r['reference'],
                      json.dumps(sorted(r['forms'])), json.dumps({f: round(p, 3) for f, p in model.scores(r['question']).items()}))
                     for r in rows])
    con.execute('CREATE INDEX cue_index ON cues (cue)')
    con.commit()
    sources = Counter(r['source'] for r in rows)
    report = dict(questions=len(rows), sources=dict(sources), cues=len({t[0] for t in table}),
                  base_rates={f: round(p, 3) for f, p in base.items()},
                  held_out_auc={s: evaluate(rows, s) for s in sources if sources[s] >= 25})
    (DB_PATH.parent / 'build_report.json').write_text(json.dumps(report, indent=1), encoding='utf-8')
    return report


def load_predictor():
    con = sqlite3.connect(DB_PATH)
    base = dict(con.execute('SELECT form, rate FROM base_rates'))
    table = list(con.execute('SELECT cue, form, support, hits, precision, lift FROM cues'))
    return Predictor(base, table)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--build', action='store_true')
    ap.add_argument('--ask', help='print the requirement profile of one question')
    args = ap.parse_args()
    if args.build:
        print(json.dumps(build(), indent=1))
    if args.ask:
        print(json.dumps({f: round(p, 2) for f, p in sorted(load_predictor().scores(args.ask).items(), key=lambda kv: -kv[1])}, indent=1))
