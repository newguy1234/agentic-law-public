"""Fast invariants for the experimental formatter, independent of model quality."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'submission'))
from evidence_context import evidence_outline


def hit(text, source='a', pos=0):
    return {'text': text, 'source': source, 'position': pos, 'kind': 'text', 'title': source}


overlap = 'This is an exact overlapping scientific passage with units and conditions. '
first = 'The first value is 12 mA. ' + overlap
second = overlap + 'The second value is 14 mA.'
out = evidence_outline([hit(second, pos=1), hit(first)], preserve_source_order=True)
assert first in out and second in out, 'A selected excerpt was lost.'
assert out.count(overlap) == 1, 'Overlap remained duplicated.'
same = evidence_outline([hit(overlap), hit(overlap, pos=3)])
assert same.count(overlap) == 1, 'Nonadjacent exact repeat remained duplicated.'
assert 'exact excerpt: 1' in same, 'Repeated windows inflated source count.'
cross = evidence_outline([hit(overlap), hit(overlap, source='b')])
assert cross.count(overlap) == 1 and 'exact excerpt: 2' in cross
conflict = evidence_outline([hit('The limit is 12 mA.'), hit('The limit is 14 mA.', source='b')])
assert 'The limit is 12 mA.' in conflict and 'The limit is 14 mA.' in conflict
gap = evidence_outline([hit(first), hit(second, pos=2)])
assert gap.count(overlap) == 2, 'Nonadjacent windows were incorrectly stitched.'
assert evidence_outline([]) == 'No matching results.'
print('Passed: excerpt preservation, overlap removal, repeat counts, cross-source labels, conflicting values, gaps, empty input.')
