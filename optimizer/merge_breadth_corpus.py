"""Merge existing source corpora without re-embedding or ingesting QA answers."""
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / 'data/candidates/papers_v58_depth.db'
ARCHIVE = ROOT / 'data/archives/papers_expanded_2961.db'
OUTPUT = ROOT / 'data/candidates/papers_v59_breadth.db'
REPORT = ROOT / 'results/corpus_breadth_20261012'


def norm(value):
    return re.sub(r'[^a-z0-9]', '', (value or '').lower())


def main():
    if OUTPUT.exists():
        raise RuntimeError('Output exists; preserve it and inspect the saved report before rerunning.')
    REPORT.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(OUTPUT)
    with sqlite3.connect(f'file:{BASE}?mode=ro', uri=True) as original:
        original.backup(db)
    incoming = sqlite3.connect(f'file:{ARCHIVE}?mode=ro', uri=True)
    incoming.row_factory = sqlite3.Row
    rows = db.execute('SELECT source,url,title FROM papers').fetchall()
    sources = {r[0] for r in rows}
    urls = {r[1] for r in rows if r[1]}
    titles = {norm(r[2]) for r in rows if norm(r[2])}
    added, skipped = [], []
    columns = [r[1] for r in db.execute('PRAGMA table_info(papers)') if r[1] != 'id']
    chunk_columns = [r[1] for r in db.execute('PRAGMA table_info(chunks)') if r[1] != 'id']
    with db:
        for paper in incoming.execute('SELECT * FROM papers ORDER BY id'):
            if paper['source'] in sources or paper['url'] in urls or (norm(paper['title']) and norm(paper['title']) in titles):
                continue
            chunks = incoming.execute('SELECT * FROM chunks WHERE paper_id=?', (paper['id'],)).fetchall()
            if not chunks or any(len(c['embedding']) != 384 for c in chunks):
                skipped.append(dict(title=paper['title'], reason='missing chunks or incompatible embeddings'))
                continue
            pid = db.execute(f"INSERT INTO papers ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})",
                             [paper[c] for c in columns]).lastrowid
            db.executemany(f"INSERT INTO chunks ({','.join(chunk_columns)}) VALUES ({','.join('?' for _ in chunk_columns)})",
                           [[pid if c == 'paper_id' else row[c] for c in chunk_columns] for row in chunks])
            terms = incoming.execute('SELECT term,surface,relation,target,count FROM terms WHERE paper_id=?', (paper['id'],)).fetchall()
            db.executemany('INSERT OR IGNORE INTO terms (term,surface,relation,target,count,paper_id) VALUES (?,?,?,?,?,?)',
                           [tuple(t) + (pid,) for t in terms])
            sources.add(paper['source'])
            if paper['url']: urls.add(paper['url'])
            titles.add(norm(paper['title']))
            added.append(dict(id=pid,title=paper['title'],source=paper['source'],topic=paper['topic'],chunks=len(chunks)))
    result = dict(base=str(BASE), archive=str(ARCHIVE), output=str(OUTPUT), added=added, skipped=skipped,
                  total_papers=db.execute('SELECT count(*) FROM papers').fetchone()[0],
                  total_chunks=db.execute('SELECT count(*) FROM chunks').fetchone()[0],
                  added_topics=dict(Counter(p['topic'] for p in added)),
                  limitations='Existing archive coverage expansion, not all newly acquired papers. Duplicate source, URL and normalized title skipped. Not a hidden benchmark inventory or proof of accuracy. Existing compatible embeddings retained.')
    db.close()
    result['sha256'] = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    (REPORT/'merge.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('added','skipped')},indent=2))


if __name__ == '__main__':
    main()
