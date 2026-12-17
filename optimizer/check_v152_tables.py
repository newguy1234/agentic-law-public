"""Lossless check for v152: table passages of every local PDF, v143 corpus_files vs v152 corpus_files, with timing.

    python optimizer/check_v152_tables.py
"""
import importlib.util
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(name, folder):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'dist' / folder / 'corpus_files.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    import pymupdf
    a = load('cf143', 'submission_v143_v135_titleroute_candidate')
    b = load('cf152', 'submission_v152_v143_tableskip_candidate')
    pdfs = sorted(p for d in ('data/eval_corpus/public_complete', 'data/eval_corpus/dones_complete', 'data/benchmarks/qasa/pdfs')
                  for p in (ROOT / d).rglob('*') if p.suffix.lower() == '.pdf')
    ta = tb = 0.0
    bad, n_tables = [], 0
    for i, p in enumerate(pdfs, 1):
        try:
            doc = pymupdf.open(str(p))
        except Exception:
            continue
        t0 = time.time(); x = a._pdf_tables(doc); t1 = time.time(); y = b._pdf_tables(doc); t2 = time.time()
        ta += t1 - t0; tb += t2 - t1; n_tables += len(x)
        if x != y:
            bad.append(p.name)
        if i % 50 == 0:
            print(f'{i}/{len(pdfs)} differing {len(bad)} | v143 {ta:.0f}s v152 {tb:.0f}s', flush=True)
    print(f'PDFs {len(pdfs)}, tables {n_tables}, differing {len(bad)} {bad[:10]}')
    print(f'table time: v143 {ta:.0f}s, v152 {tb:.0f}s ({100 * (1 - tb / ta):.0f}% less)')


if __name__ == '__main__':
    main()
