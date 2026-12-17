"""Typo-tolerant question normalisation, applied before requirements are extracted.

A word is corrected only if (1) it is unknown, i.e. absent from a vocabulary of every word in the 1,988 local
questions and reference answers plus all unit spellings, and (2) exactly one important target word is within
one edit (two for words of eight letters or more), counting insertions, deletions, substitutions and adjacent
swaps. Targets are the words requirements depend on: unit names, quantity cue words, requirement-phrase words
and words frequent in questions. Every correction is returned so nothing changes silently.

    python optimizer/normalise.py "What is the volumen in liers per secnd, and how does it diferr from the design?"
"""
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import units

ROOT = Path(__file__).resolve().parents[1]
REQ = ROOT / 'data/requirements'
_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]|[A-Za-z]")
REQUIREMENT_WORDS = """difference differences differ differs different compare compared comparing comparison versus contrast distinguish
distinguishes advantage advantages disadvantage better worse unlike whereas similar similarity mechanism cause causes caused reason
explain explains purpose role effect effects impact lead leads result results calculate calculation compute estimate estimated
approximate approximately derive formula equation value values ratio rate rates temperature pressure volume volumetric flow
velocity length thickness diameter radius current voltage energy power frequency dose activity inventory concentration
predict prediction expected happen happens would steps procedure method approach define definition describe""".split()


def damerau(a, b, limit):
    """Optimal string alignment distance, with early exit once every entry of a row exceeds `limit`."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2, prev = None, list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cost = ca != cb
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
            if prev2 is not None and i > 1 and j > 1 and ca == b[j - 2] and a[i - 2] == cb:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


@lru_cache(maxsize=1)
def vocabulary():
    known, freq = set(), {}
    db = REQ / 'requirements.sqlite'
    if db.exists():
        seen = {}
        for q, ref in sqlite3.connect(db).execute('SELECT question, reference FROM questions'):
            for w in _TOKEN.findall(q.lower()):
                freq[w] = freq.get(w, 0) + 1
                seen[w] = seen.get(w, 0) + 1
            for w in _TOKEN.findall(ref.lower()):
                seen[w] = seen.get(w, 0) + 1
        # A word seen once may itself be a typo ('volumen' occurs in one public question): require two sightings.
        known = {w for w, n in seen.items() if n >= 2}
    unit_words = {w for s, _, _ in units.SPELLINGS for w in _TOKEN.findall(s.lower())}
    quantity_words = set()
    qfile = REQ / 'quantities.json'
    if qfile.exists():
        for name, spec in json.loads(qfile.read_text(encoding='utf-8')).items():
            if not name.startswith('_'):
                for cue in spec['cues']:
                    quantity_words.update(_TOKEN.findall(cue.lower()))
    targets = {w for w in unit_words | quantity_words | set(REQUIREMENT_WORDS) if len(w) >= 4}
    targets |= {w for w, n in freq.items() if n >= 5 and len(w) >= 5}
    targets |= {w for w, n in seen.items() if n >= 3 and len(w) >= 5}   # any word seen three times in questions or references
    known |= unit_words | quantity_words | set(REQUIREMENT_WORDS)
    # Words that occur in the documents are real words, however rare in questions: never 'correct' them.
    # The package builds this from the bundled library plus the indexed corpus_dir.
    vocab_file = REQ / 'vocabulary.txt'
    if vocab_file.exists():
        known |= set(vocab_file.read_text(encoding='utf-8').split())
    return frozenset(known), tuple(sorted(targets))


def correct_word(word):
    known, targets = vocabulary()
    low = word.lower()
    if len(low) < 4 or low in known:
        return None
    limit = 1 if len(low) < 8 else 2
    best, best_d, tie = None, limit + 1, False
    for t in targets:
        d = damerau(low, t, limit)
        if d < best_d:
            best, best_d, tie = t, d, False
        elif d == best_d and t != best:
            tie = True
    if best is None or best_d > limit or tie:
        return None
    return best.capitalize() if word[0].isupper() else best


def normalise(question):
    """(normalised question, [(original, corrected)]): number words become digits, unknown near-miss words are corrected."""
    corrections = []

    def fix(m):
        word = m.group(0)
        new = correct_word(word)
        if new and new.lower() != word.lower():
            corrections.append((word, new))
            return new
        return word
    text = _TOKEN.sub(fix, question)
    return units.words_to_numbers(text), corrections


if __name__ == '__main__':
    for q in sys.argv[1:] or ['What is the volumen in liers per secnd, and how does it diferr from the design?',
                              'What is the temprature of the nitrogen hot trap in IFMIF-DONES?',
                              'Why does the Mamba modle outperform transformers on long sequnces?',
                              'What will be volumen of the main building in the IFMIF DONES facilities?']:
        text, fixes = normalise(q)
        print(q, '\n  ->', text, '\n  corrections:', fixes)
