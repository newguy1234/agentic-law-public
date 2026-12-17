"""Packaged typo correction for search queries: document vocabulary only, rapidfuzz distance, frequency tie-break.

A word of five or more letters is corrected only when it is absent from the vocabulary (words seen at least 20 times in
the bundled library, plus any word of the indexed corpus_dir) and exactly one vocabulary word is within one edit (two for
eight letters or more); among equally close candidates the most frequent wins. Only the retrieval query is corrected;
the answer prompt keeps the question as written. Needs only `rapidfuzz` (on the server) and `vocabulary_counts.json`.

    python optimizer/typo_fix.py --eval      # restoration and false-correction rates on the injected-typo set
"""
import json
from pathlib import Path
import re

_TOKEN = re.compile(r"[A-Za-z][A-Za-z'\-]*[A-Za-z]")


class TypoFixer:
    def __init__(self, counts, extra_words=(), floor=20):
        from rapidfuzz.distance import DamerauLevenshtein
        self._dl = DamerauLevenshtein
        self.counts = {w: n for w, n in counts.items() if n >= floor}
        # Any word seen in the documents at all is real ('inconsequential', 'cellphone'); only frequent words are targets.
        self.known = set(counts) | {w.lower() for w in extra_words}
        self.by_len = {}
        for w in self.counts:
            if len(w) >= 4:
                self.by_len.setdefault(len(w), []).append(w)

    def fix_word(self, word):
        # Multiple capitals mark scientific abbreviations/model names, including plurals like CAPTCHAs.
        # Ordinary sentence-initial capitalization remains eligible for correction.
        if sum(c.isupper() for c in word) >= 2:
            return None
        low = word.lower()
        if len(low) < 5 or low in self.known or not low.isalpha():
            return None
        limit = 1 if len(low) < 8 else 2
        best, best_key = None, None
        for n in range(len(low) - limit, len(low) + limit + 1):
            for cand in self.by_len.get(n, ()):
                d = self._dl.distance(low, cand, score_cutoff=limit)
                if d <= limit:
                    key = (d, -self.counts[cand])
                    if best_key is None or key < best_key:
                        best, best_key = cand, key
        if best is None:
            return None
        return best.capitalize() if word[0].isupper() else best

    def fix(self, text):
        corrections = []

        def sub(m):
            if m.start() > 0 and text[m.start() - 1] == '\\':
                return m.group(0)   # LaTeX command such as \\mathbb or \\ldots
            new = self.fix_word(m.group(0))
            if new and new.lower() != m.group(0).lower():
                corrections.append((m.group(0), new))
                return new
            return m.group(0)
        return _TOKEN.sub(sub, text), corrections


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[1]
    counts = json.loads((root / 'data/requirements/vocabulary_counts.json').read_text(encoding='utf-8'))
    fixer = TypoFixer(counts)
    clean = json.load(open(root / 'results/hh/questions_typo_clean.json', encoding='utf-8'))
    typod = json.load(open(root / 'results/hh/questions_typo.json', encoding='utf-8'))
    restored = total = false_fix = 0
    examples = []
    for c, t in zip(clean, typod):
        fixed, fixes = fixer.fix(t['question'])
        cw = {w.lower() for w in re.findall(r'[A-Za-z]{5,}', c['question'])}
        broken = set(re.findall(r'[A-Za-z]{5,}', t['question'])) - set(re.findall(r'[A-Za-z]{5,}', c['question']))
        total += len(broken)
        restored += sum(1 for o, n in fixes if o in broken and n.lower() in cw)
        f2 = fixer.fix(c['question'])[1]
        false_fix += len(f2)
        if f2:
            examples.append(f2)
    print(f'restored {restored}/{total}; false corrections on {len(clean)} clean questions: {false_fix} {examples[:8]}')
