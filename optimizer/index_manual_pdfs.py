"""Index user-supplied primary-source PDFs into the candidate database (never the sample answers).

    python optimizer/index_manual_pdfs.py <pdf> --title "..." --url https://... [--database ...]
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HUB_OFFLINE', '1')
sys.path.insert(0, str(ROOT / 'submission'))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('pdf', type=Path)
    parser.add_argument('--title', required=True)
    parser.add_argument('--url', required=True, help='canonical source URL; also the paper key')
    parser.add_argument('--database', type=Path, default=ROOT / 'data/candidates/papers_verified_gaps.db')
    args = parser.parse_args()

    import pymupdf
    from paperdb import PaperDB, chunk_text

    db = PaperDB(args.database, device='cpu')
    existing = db.conn.execute('SELECT id FROM papers WHERE source=? OR url=? OR title=?',
                               (args.url, args.url, args.title)).fetchone()
    if existing:
        print(json.dumps({'skipped': args.title, 'paper_id': existing[0]}))
        return
    if args.pdf.suffix.lower() == '.pdf':
        with pymupdf.open(args.pdf) as document:
            pages = [page.get_text() for page in document]
    else:  # full article text captured from the publisher's HTML page
        text = args.pdf.read_text(encoding='utf-8')
        pages = [text.split('\n## References')[0]]
    chunks = []
    for page_number, page_text in enumerate(pages, 1):
        for text in chunk_text(page_text, size=1000, overlap=200):
            chunks.append(dict(kind='text', text=text, position=len(chunks),
                               page=page_number if len(pages) > 1 else None,
                               embed_text=args.title + '\n' + text,
                               ctags=['provenance:verified-primary-source']))
    if not chunks:
        sys.exit('No extractable text: ' + str(args.pdf))
    pid = db.add_paper(args.url, args.url, args.title, chunks, topic='verified-competition-coverage-gap')
    stored = db.conn.execute('SELECT count(*), min(length(embedding)), max(length(embedding)) '
                             'FROM chunks WHERE paper_id=?', (pid,)).fetchone()
    if stored[0] != len(chunks) or not stored[1] or stored[1] != stored[2]:
        sys.exit('Chunk/embedding readback mismatch for ' + args.title)
    print(json.dumps(dict(title=args.title, paper_id=pid, chunks=stored[0], embedding_bytes=stored[1],
                          pdf_sha256=hashlib.sha256(args.pdf.read_bytes()).hexdigest(),
                          total_papers=db.conn.execute('SELECT count(*) FROM papers').fetchone()[0])))


if __name__ == '__main__':
    main()
