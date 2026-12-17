"""Reuse of resolved requirement-graph nodes across questions answered in the same run.

Each node ('value: main lithium loop flow rate', 'rule: lambda = ln2 / T_half') gets a canonical key: its kind, the
quantity it asks for (quantity ontology) and its content words (lower-cased, unit spellings normalised, plural and
order removed). A later node reuses a stored result when the key matches exactly, or when kind and quantity match
and the content words overlap strongly (Jaccard >= 0.75 by default). Entities are never merged across a mismatch of
distinguishing words such as identifiers or numbers. Pure Python: ships with the package.

    python optimizer/node_cache.py results/requirements_llm_v3/feature_questions.json   # measure reuse on real graphs
"""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
QUANTITIES = {k: v for k, v in json.loads((ROOT / 'data/requirements/quantities.json').read_text(encoding='utf-8')).items()
              if not k.startswith('_')}
_STOP = set('the a an of in on at for to and or its their this that with by from as is are was were be value values number '
            'which what how why when where does do used using given find found paper study approach method model data based '
            'approximately approximate about around typical nominal specific particular'.split())


def _quantity(text):
    low = text.lower()
    best = None
    for name, spec in QUANTITIES.items():
        for cue in spec['cues']:
            if re.search(r'\b' + re.escape(cue) + r'\b', low) and (best is None or len(cue) > len(best[1])):
                best = (name, cue)
    return best[0] if best else None


def _words(text):
    out = set()
    for w in re.findall(r'[a-z0-9][a-z0-9\-\.]*', text.lower()):
        w = w.strip('.-')
        if not w or w in _STOP:
            continue
        if len(w) > 4 and w.endswith('s') and not w.endswith('ss'):
            w = w[:-1]
        out.add(w)
    return out


def node_key(node):
    text = f"{node.get('what', '')}"
    return node.get('kind', ''), _quantity(text), frozenset(_words(text))


def _distinguishing(words):
    """Identifiers and numbers: 'hx1', 'be-7', '2024', 'rig 45' parts must agree for two nodes to be the same."""
    return {w for w in words if re.search(r'\d', w) or re.fullmatch(r'[a-z]{1,3}\d*', w)}


class NodeCache:
    def __init__(self, threshold=0.75):
        self.threshold = threshold
        self.exact = {}
        self.entries = []

    def lookup(self, node):
        key = node_key(node)
        if key in self.exact:
            return self.exact[key], 'exact'
        kind, quantity, words = key
        if not words:
            return None, None
        best, best_j = None, 0.0
        for (k2, q2, w2), result in self.entries:
            if k2 != kind or q2 != quantity or _distinguishing(words) != _distinguishing(w2):
                continue
            j = len(words & w2) / len(words | w2)
            if j > best_j:
                best, best_j = result, j
        return (best, f'near {best_j:.2f}') if best is not None and best_j >= self.threshold else (None, None)

    def store(self, node, result):
        key = node_key(node)
        self.exact[key] = result
        self.entries.append((key, result))


def measure(path):
    """How many graph nodes would be reused if questions were answered in file order."""
    rows = json.loads(Path(path).read_text(encoding='utf-8'))
    cache, total, reused, examples = NodeCache(), 0, {'exact': 0, 'near': 0}, []
    for r in rows:
        for node in (r.get('llm') or {}).get('graph') or []:
            if node.get('kind') in ('combination',):
                continue   # combinations are question-specific
            total += 1
            hit, how = cache.lookup(node)
            if hit is not None:
                reused['exact' if how == 'exact' else 'near'] += 1
                if len(examples) < 25:
                    examples.append((how, node.get('what'), hit))
            else:
                cache.store(node, f"{r['id']}: {node.get('what')}")
    return dict(questions=len(rows), nodes=total, reused=reused, reuse_rate=round(sum(reused.values()) / max(1, total), 3)), examples


if __name__ == '__main__':
    report, examples = measure(sys.argv[1])
    print(json.dumps(report, indent=1))
    for how, what, hit in examples:
        print(f'  [{how}] {what!r:60.60}  <=  {hit[:90]}')
