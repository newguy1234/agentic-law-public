"""Prune the bundled library (papers.db): drop generic AI-topic papers that never reach a context (AI questions draw
0-0.5% of context from the library; these topics gave at most 4 passages each over 70 dev questions) and, in the kept
papers, reference-list, acknowledgement/funding and licence/affiliation chunks. The corpus_dir index is untouched.

    python optimizer/prune_library.py <in papers.db> <out papers.db>
"""
import re
import shutil
import sqlite3
import sys
import zlib

GENERIC = {'peft', 'rag', 'prompting', 'knowledge-graph', 'knowledge-fusion', 'domain-qa', 'llm-eval', 'fuzzy'}
REF = re.compile(r'(\[\d{1,3}\]|^\s*\d{1,3}\.\s)[^\[]{10,250}?(\(\d{4}\)|\b(19|20)\d{2}\b)', re.M)
DOI = re.compile(r'doi\.org|doi:|arXiv:\d|et al\.,', re.I)
ACK = re.compile(r'\b(acknowledg(e)?ments?|this work (has been|was) (carried out|supported|funded)|grant agreement|'
                 r'euratom research and training)\b', re.I)
LIC = re.compile(r'(creative commons|all rights reserved|©|\(c\) \d{4}|published by elsevier|licensee mdpi|'
                 r'open access article|this article is licensed|permits unrestricted use|corresponding author|'
                 r'e-mail address|@[a-z0-9-]+\.(edu|org|com|es|it|de|fr|eu))', re.I)


def junk(text: str) -> str | None:
    n = len(text)
    refs = len(REF.findall(text)) + len(DOI.findall(text))
    if refs >= 4 or (refs >= 2 and n < 800):
        return 'refs'
    if ACK.search(text) and n < 1500:
        return 'ack'
    if len(LIC.findall(text)) >= 2 and n < 1500:
        return 'boilerplate'
    return None


def main():
    src, out = sys.argv[1:3]
    shutil.copy2(src, out)
    db = sqlite3.connect(out)
    db.execute('PRAGMA foreign_keys = ON')
    gen = [pid for pid, topic in db.execute('SELECT id, topic FROM papers') if topic in GENERIC]
    db.executemany('DELETE FROM terms WHERE paper_id = ?', [(p,) for p in gen])
    db.executemany('DELETE FROM chunks WHERE paper_id = ?', [(p,) for p in gen])
    db.executemany('DELETE FROM papers WHERE id = ?', [(p,) for p in gen])
    drop, why = [], {}
    for cid, text_z in db.execute('SELECT id, text_z FROM chunks'):
        k = junk(zlib.decompress(text_z).decode('utf-8') if text_z else '')
        if k:
            drop.append((cid,))
            why[k] = why.get(k, 0) + 1
    db.executemany('DELETE FROM chunks WHERE id = ?', drop)
    db.commit()
    db.execute('VACUUM')
    n_p, n_c = (db.execute(f'SELECT COUNT(*) FROM {t}').fetchone()[0] for t in ('papers', 'chunks'))
    print(f'dropped {len(gen)} generic-topic papers, junk chunks {why}; kept {n_p} papers, {n_c} chunks')


if __name__ == '__main__':
    main()
