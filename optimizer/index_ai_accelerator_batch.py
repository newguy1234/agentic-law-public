"""Index inspected primary-source manifest into the working breadth corpus."""
import json
import os
from pathlib import Path
import sqlite3
import sys

ROOT = Path(__file__).resolve().parent.parent
os.environ['HF_HUB_OFFLINE'] = '1'
sys.path.insert(0, str(ROOT / 'submission'))


def main():
    import torch
    import pymupdf
    from paperdb import PaperDB, chunk_text
    torch.set_num_threads(2)
    path = ROOT / sys.argv[1]
    rows = json.loads(path.read_text())
    db = PaperDB(ROOT / 'data/candidates/papers_v59_breadth.db', device='cpu')
    for item in rows:
        if item['status'] != 'downloaded':
            continue
        existing = db.conn.execute('SELECT id FROM papers WHERE source=? OR url=? OR title=?',
                                   (item['url'], item['url'], item['title'])).fetchone()
        if existing:
            item.update(status='already_indexed', paper_id=existing[0])
            continue
        chunks = []
        with pymupdf.open(ROOT / item['path']) as document:
            for page_number, page in enumerate(document, 1):
                for text in chunk_text(page.get_text(), size=1000, overlap=200):
                    chunks.append(dict(kind='text', text=text, position=len(chunks), page=page_number,
                                       embed_text=item['title']+'\n'+text,
                                       ctags=['provenance:primary-source', 'domain:ai-particle-accelerators']))
        if not chunks:
            raise RuntimeError('Empty extraction: '+item['title'])
        pid = db.add_paper(item['url'], item['url'], item['title'], chunks,
                           topic=item.get('topic') or 'ai-particle-accelerators')
        item.update(status='indexed', paper_id=pid, chunks=len(chunks))
        path.write_text(json.dumps(rows, indent=2))
        print(item['key'], pid, len(chunks), flush=True)
    path.write_text(json.dumps(rows, indent=2))
    with sqlite3.connect(ROOT / 'submission/papers.db') as destination:
        db.conn.backup(destination)
    print('Working database synchronized:', db.conn.execute('SELECT count(*) FROM papers').fetchone()[0], flush=True)


if __name__ == '__main__':
    main()
