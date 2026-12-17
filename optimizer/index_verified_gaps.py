"""Index acquired primary-source PDFs into a separate, resumable candidate database."""
import hashlib
import json
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('OMP_NUM_THREADS', '2')
sys.path.insert(0, str(ROOT / 'submission'))


def main():
    import fitz
    import torch
    from paperdb import PaperDB, chunk_text
    torch.set_num_threads(2)
    ledger_path = ROOT / 'results/competition_source_audit_20261011/gap_acquisition.json'
    ledger = json.loads(ledger_path.read_text(encoding='utf-8'))
    target = ROOT / 'data/candidates/papers_verified_gaps.db'
    target.parent.mkdir(parents=True, exist_ok=True)
    base = ROOT / 'submission/papers.db'
    if not target.exists():
        staging = target.with_suffix('.building.db')
        with closing(sqlite3.connect(base.as_uri() + '?mode=ro', uri=True)) as source:
            with closing(sqlite3.connect(staging)) as destination:
                source.backup(destination)
        staging.replace(target)
    db = PaperDB(target, device='cpu')
    indexed = []
    for row in ledger['papers']:
        if not row.get('pdf'):
            continue
        pdf = Path(row['pdf'])
        chunks = []
        with fitz.open(pdf) as document:
            for page_number, page in enumerate(document, 1):
                for text in chunk_text(page.get_text(), size=1000, overlap=200):
                    chunks.append(dict(kind='text', text=text, position=len(chunks), page=page_number,
                                       embed_text=row['title'] + '\n' + text,
                                       ctags=['provenance:verified-primary-source']))
        if not chunks:
            raise RuntimeError('No extractable text: ' + str(pdf))
        existing = db.conn.execute('SELECT id FROM papers WHERE source=? OR url=?',
                                   (row['source_url'], row['source_url'])).fetchone()
        pid = existing[0] if existing else db.add_paper(
            row['source_url'], row['source_url'], row['title'], chunks,
            topic='verified-competition-coverage-gap')
        stored = db.conn.execute('SELECT count(*), min(length(embedding)), max(length(embedding)) '
                                 'FROM chunks WHERE paper_id=?', (pid,)).fetchone()
        if stored[0] != len(chunks) or not stored[1] or stored[1] != stored[2]:
            raise RuntimeError('Chunk/embedding readback mismatch for ' + row['id'])
        result = dict(id=row['id'], paper_id=pid, chunks=stored[0], embedding_bytes=stored[1],
                      pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest())
        row.update(candidate_indexed=True, candidate_database=str(target), indexed_chunks=stored[0],
                   note='Full-text passages indexed with page provenance; answer support not yet graded. '
                        'Preprint version; competition ZIP unchanged.')
        indexed.append(result)
        print(json.dumps(result), flush=True)
    report = dict(database=str(target), base_database=str(base), indexed=indexed,
                  total_papers=db.conn.execute('SELECT count(*) FROM papers').fetchone()[0],
                  total_chunks=db.conn.execute('SELECT count(*) FROM chunks').fetchone()[0],
                  pending=[r['id'] for r in ledger['papers'] if not r.get('candidate_indexed')],
                  production_enabled=False)
    db.conn.close()
    ledger_path.write_text(json.dumps(ledger, indent=2), encoding='utf-8')
    (ledger_path.parent / 'candidate_index.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
