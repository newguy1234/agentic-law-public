"""Dependency-free measurement records: spaCy's owner attachment distilled into a tiny linear model.

Runtime needs only `re`, the unit module and a JSON file of weights (no parser model): for each value+unit, the
candidate owners are the runs of content words in the same clause; a logistic-regression scorer trained to agree
with spaCy's dependency-based owner (measurements.py) picks one. Training and the held-out agreement report:

    python optimizer/measurements_lite.py --train results/hh/features results/hh/features_accel
"""
import argparse
import gzip
import json
import math
from pathlib import Path
import random
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import units

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / 'data/requirements/owner_weights.json'
QUANTITIES = {k: v for k, v in json.loads((ROOT / 'data/requirements/quantities.json').read_text(encoding='utf-8')).items()
              if not k.startswith('_')}
UNIT_QUANTITY = {}
for _name, _spec in QUANTITIES.items():
    for _u in _spec['units']:
        _c = units.canonical_unit(_u)
        if _c:
            UNIT_QUANTITY.setdefault(_c, _name)
# Nouns naming a quantity are passed over: the owner is what the quantity belongs to. (Cue adjectives such as
# 'hot' or 'cold' are deliberately not here: 'nitrogen hot trap' is an owner.)
QUANTITY_WORDS = set('temperature temperatures rate rates flow flows flowrate pressure pressures length lengths thickness diameter '
                     'radius width height distance size area volume volumes mass weight energy energies power current currents voltage '
                     'frequency time times duration period lifetime half-life dose doses activity flux fluence concentration ratio fraction '
                     'percentage efficiency value values level levels amount range speed velocity capacity inventory gradient field '
                     'nominal maximum minimum average typical approximately about around roughly nearly almost up least most peak total'.split())
FUNCTION = set('the a an of in on at for to and or but with by from as is are was were be been being has have had its their this that '
               'these those which who whom whose it they we our your his her there here than then so such into onto over under between '
               'within without about above below after before during per each every any all some no not only also both either neither '
               'while whereas when where how what why can could may might shall should will would must do does did done'.split())
VERBISH = re.compile(r'^(?:is|are|was|were|be|been|has|have|had|operat\w*|run\w*|reach\w*|extract\w*|kept|keep\w*|maintain\w*|set|equal\w*|'
                     r'amount\w*|correspond\w*|yield\w*|give\w*|produc\w*|deliver\w*|achiev\w*|measur\w*|estimat\w*|calculat\w*|'
                     r'requir\w*|need\w*|exceed\w*|lies|lie|rang\w*|vari\w*|increas\w*|decreas\w*|\w+ed|\w+es)$')
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9\-']*|\d+(?:[.,]\d+)?|[^\sA-Za-z0-9]")
_CLAUSE_BREAK = {'.', ';', '(', ')', '?', '!', ':', 'while', 'whereas', 'which', 'where'}
FEATURES = ('bias', 'left', 'dist', 'dist2', 'verb_between', 'prep_between', 'copula_between', 'of_right_before', 'acronym',
            'capital', 'length', 'adjacent', 'comma_between', 'clause_subject', 'prev_sentence', 'clause_break', 'right_after')


def _candidates(tokens, num_index):
    """Runs of content tokens in the clause around tokens[num_index]: (start, end, features)."""
    # Look back to the start of the previous sentence and forward to the end of this one; clause breaks become
    # features instead of hard stops, so the model learns how far an owner can be.
    # A wider window (previous sentence) raised the candidate ceiling on MeasEval from 0.62 to 0.82 but lowered
    # accuracy from 0.40 to 0.37 with this linear scorer, so the clause window stays.
    lo = num_index
    while lo > 0 and tokens[lo - 1] not in _CLAUSE_BREAK:
        lo -= 1
    hi = num_index
    while hi < len(tokens) - 1 and tokens[hi + 1] not in _CLAUSE_BREAK:
        hi += 1
    runs, i = [], lo
    while i <= hi:
        t = tokens[i]
        content = (t[0].isalpha() and t.lower() not in FUNCTION and t.lower() not in QUANTITY_WORDS and not VERBISH.match(t.lower())
                   and not (t in units._LOOKUP_EXACT or t.lower() in units._LOOKUP_LOWER))
        if content and i != num_index:
            j = i
            while j + 1 <= hi and j + 1 != num_index and tokens[j + 1][:1].isalpha() and tokens[j + 1].lower() not in FUNCTION \
                    and tokens[j + 1].lower() not in QUANTITY_WORDS and not VERBISH.match(tokens[j + 1].lower()) and j - i < 3:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    out = []
    first_run = runs[0] if runs else None
    for s, e in runs:
        left = e < num_index
        between = tokens[e + 1:num_index] if left else tokens[num_index + 1:s]
        sentence_break = any(w in ('.', '?', '!') for w in between)
        clause_break = any(w in _CLAUSE_BREAK for w in between)
        words = [w.lower() for w in between]
        phrase = tokens[s:e + 1]
        dist = (num_index - e) if left else (s - num_index)
        out.append((s, e, {
            'bias': 1.0, 'left': float(left), 'dist': dist / 10, 'dist2': (dist / 10) ** 2,
            'verb_between': float(any(VERBISH.match(w) for w in words)),
            'prep_between': float(any(w in ('of', 'at', 'in', 'for', 'to', 'from', 'with') for w in words)),
            'copula_between': float(any(w in ('is', 'are', 'was', 'were', 'be') for w in words)),
            'of_right_before': float(bool(words) and words[-1] == 'of') if left else 0.0,
            'acronym': float(any(sum(c.isupper() for c in w) >= 2 for w in phrase)),
            'capital': float(phrase[0][:1].isupper()), 'length': len(phrase) / 3,
            'adjacent': float(dist <= 2), 'comma_between': float(',' in between),
            'clause_subject': float((s, e) == first_run and left), 'prev_sentence': float(sentence_break),
            'clause_break': float(clause_break), 'right_after': float(not left and dist <= 3)}))
    return out


def tokens_and_numbers(text):
    tokens, starts = [], []
    for m in _TOKEN.finditer(text):
        tokens.append(m.group(0))
        starts.append(m.start())
    return tokens, starts


def records(text, weights=None):
    """[(entity, quantity, value, unit)] like measurements.records, without a parser."""
    weights = weights or load_weights()
    tokens, starts = tokens_and_numbers(text[:20000])
    out = []
    for value, unit, start, end in units.find_quantity_spans(text[:20000]):
        idx = next((i for i, s in enumerate(starts) if s >= start and tokens[i][0].isdigit()), None)
        if idx is None:
            continue
        best, best_score = '', -1e9
        for s, e, f in _candidates(tokens, idx):
            score = sum(weights.get(k, 0.0) * v for k, v in f.items())
            if score > best_score:
                best, best_score = ' '.join(tokens[s:e + 1]), score
        out.append((best.lower(), UNIT_QUANTITY.get(unit), value, unit))
    return out


_W = None


def load_weights():
    global _W
    if _W is None:
        _W = json.loads(WEIGHTS.read_text(encoding='utf-8')) if WEIGHTS.exists() else {'bias': 0.0, 'left': 1.0, 'dist': -1.0, 'clause_subject': 1.0}
    return _W


def train(feature_dirs):
    """Fit the scorer to agree with spaCy's owner on cached passages; report held-out agreement."""
    import measurements
    from sklearn.linear_model import LogisticRegression
    with gzip.open(measurements.CACHE, 'rt', encoding='utf-8') as handle:
        teacher = json.load(handle)
    texts = {}
    for d in feature_dirs:
        for path in Path(d).glob('*.json.gz'):
            with gzip.open(path, 'rt', encoding='utf-8') as handle:
                for p in json.load(handle)['passages'].values():
                    k = measurements.key(p['text'])
                    if teacher.get(k):
                        texts[k] = p['text'][:20000]
    keys = sorted(texts)
    random.Random(5).shuffle(keys)
    split = int(len(keys) * 0.8)
    groups = {'train': keys[:split], 'test': keys[split:]}
    data = {}
    for name, ks in groups.items():
        items = []
        for k in ks:
            text = texts[k]
            tokens, starts = tokens_and_numbers(text)
            spans = units.find_quantity_spans(text)
            for (entity, quantity, value, unit), (v2, u2, start, end) in zip(teacher[k], spans):
                if not entity:
                    continue
                idx = next((i for i, s in enumerate(starts) if s >= start and tokens[i][0].isdigit()), None)
                if idx is None:
                    continue
                cands = _candidates(tokens, idx)
                head = entity.split()[-1]
                labels = [float(head in [t.lower() for t in tokens[s:e + 1]]) for s, e, _ in cands]
                if cands and any(labels):
                    items.append((cands, labels, entity))
        data[name] = items
    x = [[f[k] for k in FEATURES] for cands, labels, _ in data['train'] for _, _, f in cands]
    y = [l for cands, labels, _ in data['train'] for l in labels]
    model = LogisticRegression(max_iter=2000, C=1.0).fit(x, y)
    weights = dict(zip(FEATURES, (float(w) for w in model.coef_[0])))
    weights['bias'] += float(model.intercept_[0])

    def accuracy(items, w):
        hit = 0
        for cands, labels, _ in items:
            scores = [sum(w.get(k, 0.0) * f[k] for k in FEATURES) for _, _, f in cands]
            hit += labels[max(range(len(cands)), key=lambda i: scores[i])] == 1.0
        return hit / max(1, len(items))
    nearest_left = {'left': 3.0, 'dist': -1.0}
    report = dict(train_items=len(data['train']), test_items=len(data['test']),
                  held_out_agreement=accuracy(data['test'], weights),
                  baseline_nearest_left_noun=accuracy(data['test'], nearest_left),
                  oracle_candidate_coverage='only questions where a candidate contains spaCy\'s head word are scored')
    WEIGHTS.write_text(json.dumps(weights, indent=1), encoding='utf-8')
    return report


def train_measeval(train_dir, eval_dir):
    """Fit the owner scorer on MeasEval's human MeasuredEntity annotations (train split); score on the eval split."""
    import csv
    from sklearn.linear_model import LogisticRegression

    def load(split_dir):
        split = Path(split_dir)
        items = []
        texts = {p.stem: p.read_text(encoding='utf-8') for p in list((split / 'text').glob('*.txt')) + list((split / 'txt').glob('*.txt'))}
        for tsv in sorted((split / 'tsv').glob('*.tsv')):
            rows = list(csv.DictReader(open(tsv, encoding='utf-8'), delimiter='\t'))
            if not rows or rows[0]['docId'] not in texts:
                continue
            text = texts[rows[0]['docId']]
            tokens, starts = tokens_and_numbers(text)
            quantities = {r['annotId']: r for r in rows if r['annotType'] == 'Quantity'}
            for r in rows:
                if r['annotType'] != 'MeasuredEntity':
                    continue
                try:
                    q = quantities.get(json.loads(r['other'] or '{}').get('HasQuantity'))
                except ValueError:
                    q = None
                if not q:
                    continue
                qs = int(q['startOffset'])
                idx = next((i for i, s in enumerate(starts) if s >= qs and tokens[i][:1].isdigit()), None)
                if idx is None:
                    continue
                gold = {w for w in re.findall(r'[a-z0-9][a-z0-9\-]*', r['text'].lower()) if w not in FUNCTION}
                cands = _candidates(tokens, idx)
                labels = [float(bool(gold & {w.lower() for w in tokens[s:e + 1]})) for s, e, _ in cands]
                if cands:
                    items.append((cands, labels))
        return items
    train_items, eval_items = load(train_dir), load(eval_dir)
    fit = [(c, l) for c, l in train_items if any(l)]
    model = LogisticRegression(max_iter=3000, C=1.0, class_weight='balanced').fit(
        [[f[k] for k in FEATURES] for c, l in fit for _, _, f in c], [x for c, l in fit for x in l])
    weights = dict(zip(FEATURES, (float(w) for w in model.coef_[0])))
    weights['bias'] += float(model.intercept_[0])

    def accuracy(items, w):
        scored = [(c, l) for c, l in items]
        hit = sum(l[max(range(len(c)), key=lambda i: sum(w.get(k, 0.0) * c[i][2][k] for k in FEATURES))] == 1.0 for c, l in scored)
        return round(hit / max(1, len(scored)), 3)
    report = dict(train_pairs=len(train_items), eval_pairs=len(eval_items),
                  eval_candidate_ceiling=round(sum(any(l) for c, l in eval_items) / max(1, len(eval_items)), 3),
                  eval_accuracy_measeval_trained=accuracy(eval_items, weights),
                  eval_accuracy_spacy_distilled=accuracy(eval_items, load_weights()),
                  eval_accuracy_nearest_left=accuracy(eval_items, {'left': 3.0, 'dist': -1.0}))
    return report, weights


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--train', nargs='*')
    ap.add_argument('--demo', action='store_true')
    ap.add_argument('--measeval', nargs=2, metavar=('TRAIN_DIR', 'EVAL_DIR'))
    ap.add_argument('--save', action='store_true', help='write the MeasEval-trained weights as the shipped weights')
    args = ap.parse_args()
    if args.train:
        print(json.dumps(train(args.train), indent=1))
    if args.measeval:
        report, weights = train_measeval(*args.measeval)
        print(json.dumps(report, indent=1))
        if args.save:
            WEIGHTS.write_text(json.dumps(weights, indent=1), encoding='utf-8')
    if args.demo:
        for text in ['Nitrogen are trapped mainly in the nitrogen hot trap operated at 600 °C or higher.',
                     'The main loop operates at a nominal flow rate of 97.5 l/s, while the ICS extracts about 2.015 l/s.',
                     'Be-7 has a half-life of 53.22 days.', 'The lithium mass flow rate on the shell side of HX1 is 49.7 kg/s.']:
            print(text, '\n  ->', records(text))
