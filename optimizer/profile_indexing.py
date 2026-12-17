"""Per-stage indexing time of a submission package on a corpus (CPU; embedding excluded, chunks counted).

    python optimizer/profile_indexing.py --package dist/submission_v85_notes_protected_candidate --corpus data/eval_corpus/public_complete
"""
import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['HF_HUB_OFFLINE'] = '1'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--package', required=True)
    ap.add_argument('--corpus', required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.package).resolve()))
    import pymupdf
    import main as m
    from paperdb import chunk_text
    t = defaultdict(float)
    n = defaultdict(int)
    files = [p for p in sorted(Path(args.corpus).rglob('*.pdf'))]
    for path in files:
        try:
            s = time.time()
            doc = pymupdf.open(path)
            pages_text = [page.get_text() for page in doc]
            text = '\n'.join(pages_text)
            paras = list(chunk_text(text))
            t['open+get_text+chunk'] += time.time() - s
            n['text chunks'] += len(paras)
            s = time.time()
            tables = m._pdf_tables(doc)
            t['find_tables'] += time.time() - s
            n['tables'] += len(tables)
            s = time.time()
            from figure_index import document_figure_passages
            fp = document_figure_passages(doc, pages_text=pages_text, plot_data=False)
            t['figure passages (no plots)'] += time.time() - s
            s = time.time()
            fp2 = document_figure_passages(doc, pages_text=pages_text, plot_data=True)
            t['figure passages plots extra'] += time.time() - s - t.get('_last', 0)
            n['figure passages'] += len(fp2)
            s = time.time()
            title = m._pdf_title(doc, path.stem)
            notes = m._figure_notes(path, title, text)
            t['title+notes'] += time.time() - s
            n['notes'] += len(notes)
            doc.close()
        except Exception as e:
            print('skip', path.name, repr(e)[:80])
    # the plot pass recomputes the no-plot work; report the difference
    t['figure passages plots extra'] -= t['figure passages (no plots)']
    total = sum(v for k, v in t.items() if not k.startswith('_'))
    print(f'{len(files)} PDFs, CPU seconds per stage:')
    for k, v in sorted(t.items(), key=lambda kv: -kv[1]):
        if not k.startswith('_'):
            print(f'  {k:32s} {v:7.1f} s  ({v / total:.0%})')
    print('counts', dict(n))


if __name__ == '__main__':
    main()
