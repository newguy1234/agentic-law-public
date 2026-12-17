"""Score the measurement-record extractors on MeasEval (SemEval-2021 Task 8), never used for building them.

Reports, on the evaluation split:
  quantity recall    gold Quantity spans (with a unit) that units.find_quantity_spans overlaps
  quantity precision our value+unit spans that overlap any gold Quantity
  owner accuracy     for matched quantities with a gold MeasuredEntity: our owner phrase shares a content word
                     with the gold entity text (spaCy version, and the parser-free version that would ship)

    python -I optimizer/eval_measeval.py data/benchmarks_ood/measeval/MeasEval-main/data/eval
"""
import csv
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measurements
import measurements_lite
import units

_STOP = {'the', 'a', 'an', 'of', 'in', 'on', 'at', 'for', 'to', 'and', 'or', 'its', 'their', 'this', 'that', 'with', 'by', 'from'}


def words(text):
    return {w for w in re.findall(r'[a-z0-9][a-z0-9\-]*', text.lower()) if w not in _STOP}


def main(split_dir):
    split = Path(split_dir)
    gold = {}
    for tsv in sorted((split / 'tsv').glob('*.tsv')):
        with open(tsv, encoding='utf-8') as handle:
            for row in csv.DictReader(handle, delimiter='\t'):
                gold.setdefault(row['docId'], []).append(row)
    texts = {p.stem: p.read_text(encoding='utf-8') for p in (split / 'text').glob('*.txt')}
    stats = dict(docs=0, gold_quantities=0, gold_with_unit=0, found=0, ours=0, ours_matched=0,
                 owner_pairs=0, owner_spacy=0, owner_lite=0, owner_lite_any=0)
    weights = measurements_lite.load_weights()
    for doc_id, rows in gold.items():
        text = texts.get(doc_id)
        if text is None:
            continue
        stats['docs'] += 1
        quantities = {r['annotId']: r for r in rows if r['annotType'] == 'Quantity'}
        entity_of = {}
        for r in rows:
            if r['annotType'] == 'MeasuredEntity':
                try:
                    other = json.loads(r['other']) if r['other'] else {}
                except ValueError:
                    other = {}
                if other.get('HasQuantity'):
                    entity_of[other['HasQuantity']] = r['text']
        spans = units.find_quantity_spans(text)
        stats['ours'] += len(spans)
        spacy_records = measurements.records(text)
        lite_records = measurements_lite.records(text, weights)
        for (value, unit, start, end), rec_s, rec_l in zip(spans, spacy_records, lite_records):
            if any(int(q['startOffset']) < end and start < int(q['endOffset']) for q in quantities.values()):
                stats['ours_matched'] += 1
        for qid, q in quantities.items():
            stats['gold_quantities'] += 1
            qs, qe = int(q['startOffset']), int(q['endOffset'])
            has_unit = bool(re.search(r'[A-Za-z%°µμ]', q['text']))
            stats['gold_with_unit'] += has_unit
            hit = next((i for i, (v, u, s, e) in enumerate(spans) if s < qe and qs < e), None)
            if hit is None or not has_unit:
                continue
            stats['found'] += 1
            if qid in entity_of:
                stats['owner_pairs'] += 1
                gold_words = words(entity_of[qid])
                if hit < len(spacy_records) and words(spacy_records[hit][0]) & gold_words:
                    stats['owner_spacy'] += 1
                if hit < len(lite_records) and words(lite_records[hit][0]) & gold_words:
                    stats['owner_lite'] += 1
    report = dict(stats,
                  quantity_recall_with_unit=round(stats['found'] / max(1, stats['gold_with_unit']), 3),
                  quantity_precision=round(stats['ours_matched'] / max(1, stats['ours']), 3),
                  owner_accuracy_spacy=round(stats['owner_spacy'] / max(1, stats['owner_pairs']), 3),
                  owner_accuracy_parser_free=round(stats['owner_lite'] / max(1, stats['owner_pairs']), 3))
    print(json.dumps(report, indent=1))
    return report


if __name__ == '__main__':
    main(sys.argv[1])
