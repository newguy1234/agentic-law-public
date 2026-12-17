"""Display-only exponents: retrieval stays on PyMuPDF's plain text; the passages the model reads get their raised
exponents back ("1018 n/m2/s" -> "10^18 n/m^2/s"). A word is rewritten only between the same two neighbouring words as
on the PDF page where it carries an exponent, so "105 mA" stays while "of 105 n/s" (printed 10^5) changes. Bare raised
numbers (footnote marks) and ^0/^1 indices are left alone.

    python optimizer/exponent_display.py dones samples25 scidqa60 spiqaB60
Writes results/evaluator_v2_20261014/ctx_v138/contexts_<set>.json from v135's contexts, for an exact A/B.
"""
import difflib
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_sweep import CORPORA

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / 'results/evaluator_v2_20261014'
sys.path.insert(0, str(ROOT / 'dist/submission_v135_v134_routedstop_candidate'))
BASE = {'dones': 'ctx_v114', 'samples25': 'ctx_v114', 'scidqa60': 'sweep_S0', 'spiqaB60': 'sweep_S0'}
_KEEP = re.compile(r'(?:\b10\^-?[1-9]\d*|[A-Za-zμσ]\^(?:-[1-9]|[2-9]))')


def triples(plain: str, math: str):
    """((previous word, plain word, next word), exponent word) for each one-for-one exponent change on a page."""
    a, b = plain.split(), math.split()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag != 'replace' or i2 - i1 != j2 - j1:
            continue
        for k in range(i2 - i1):
            i, x, y = i1 + k, a[i1 + k], b[j1 + k]
            if y.replace('^', '') == x and _KEEP.search(y) and 0 < i < len(a) - 1:
                yield (a[i - 1], x, a[i + 1]), y


def corpus_table(corpus: Path) -> dict[tuple[str, str, str], str]:
    import fitz
    from sciarith.pdf_text import page_text
    seen = {}
    for pdf in sorted(corpus.rglob('*.pdf')):
        try:
            with fitz.open(pdf) as doc:
                for page in doc:
                    plain, math = page.get_text(), page_text(page, subscripts=False)[0]
                    if plain != math:
                        for key, y in triples(plain, math):
                            seen.setdefault(key, set()).add(y)
        except Exception as e:
            print(f'skipped {pdf.name}: {e!r}')
    return {k: next(iter(v)) for k, v in seen.items() if len(v) == 1}


def apply_table(text: str, table: dict) -> tuple[str, list[tuple[str, str]]]:
    """Rewrite matching words in place, keeping all whitespace."""
    parts = re.split(r'(\s+)', text)
    words = parts[::2]
    changes = []
    for i in range(1, len(words) - 1):
        y = table.get((words[i - 1], words[i], words[i + 1]))
        if y:
            changes.append((words[i], y))
            parts[2 * i] = y
    return ''.join(parts), changes


def main():
    from collections import Counter
    out = E / 'ctx_v138'
    out.mkdir(exist_ok=True)
    for s in sys.argv[1:]:
        table = corpus_table(ROOT / CORPORA[s][0])
        rows = json.loads((E / BASE[s] / f'contexts_{s}.json').read_text(encoding='utf-8'))
        changed, words = 0, Counter()
        for r in rows:
            r['contexts']['candidate'], ch = apply_table(r['contexts']['candidate'], table)
            changed += bool(ch)
            words.update(f'{x} -> {y}' for x, y in ch)
        (out / f'contexts_{s}.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
        print(s, 'table', len(table), 'contexts changed', changed, '/', len(rows), 'words', sum(words.values()),
              words.most_common(40), flush=True)


if __name__ == '__main__':
    main()
