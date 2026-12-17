"""Conservative named-paper retrieval diagnostic. No model, reference answers or production changes.

Only explicit arXiv IDs or distinctive title names nominate papers. Ambiguous names abstain.
SQLite FTS ranks excerpts inside nominated papers; its score is relevance, not truth probability.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import sqlite3
import zlib

ROOT = Path(__file__).resolve().parent.parent


def words(text):
    return re.findall(r'[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*', text)


class NamedPaperProbe:
    def __init__(self, database):
        self.db = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
        self.db.row_factory = sqlite3.Row
        self.papers = {r['id']: dict(r) for r in self.db.execute('SELECT id,title,source,url FROM papers')}
        self.names = defaultdict(set)
        for pid, paper in self.papers.items():
            title = paper['title']
            title_words = words(title)
            parenthetical = set(words(' '.join(re.findall(r'\(([^)]+)\)', title))))
            for index, token in enumerate(title_words):
                # Uppercase publisher titles are not acronym dictionaries. A name in a
                # follow-up title (e.g. Speech SIMCLR) does not establish original-paper identity.
                declared_name = index == 0 or token in parenthetical
                distinctive = (declared_name and len(token) >= 5 and not title.isupper() and
                               (token.isupper() or re.search(r'[a-z][A-Z]', token)))
                if distinctive:
                    self.names[token.casefold()].add(pid)
            for ident in re.findall(r'\b\d{4}\.\d{4,5}\b', paper['source'] + ' ' + (paper['url'] or '')):
                self.names[ident].add(pid)

    def query(self, question, limit=6):
        tokens = {t.casefold() for t in words(question)}
        tokens.update(re.findall(r'\b\d{4}\.\d{4,5}\b', question))
        identity_tokens = {t.casefold() for t in words(question)
                           if t.isupper() or re.search(r'[a-z][A-Z]', t)}
        identity_tokens.update(re.findall(r'\b\d{4}\.\d{4,5}\b', question))
        matched = {name: sorted(self.names[name]) for name in sorted(identity_tokens) if name in self.names}
        eligible = set()
        ambiguous = {}
        for name, ids in matched.items():
            if len(ids) == 1:
                eligible.update(ids)
            else:
                ambiguous[name] = ids
        if len(eligible) > 2:
            return dict(status='ambiguous_multiple_papers', matches=matched, passages=[])
        if not eligible:
            return dict(status='ambiguous_name' if ambiguous else 'no_distinctive_identity_match',
                        matches=matched, passages=[])
        scratch = sqlite3.connect(':memory:')
        try:
            scratch.execute('CREATE VIRTUAL TABLE evidence USING fts5(text, chunk_id UNINDEXED)')
            chunks = {}
            for pid in sorted(eligible):
                for row in self.db.execute('SELECT id,page,position,text_z FROM chunks WHERE paper_id=?', (pid,)):
                    text = zlib.decompress(row['text_z']).decode('utf-8')
                    chunks[row['id']] = dict(chunk_id=row['id'], paper_id=pid, page=row['page'],
                                             position=row['position'], text=text, **{
                                             k: self.papers[pid][k] for k in ['title', 'source', 'url']})
                    scratch.execute('INSERT INTO evidence(text,chunk_id) VALUES (?,?)', (text, row['id']))
            stop = {'what','which','when','where','does','this','that','with','from','have','were','their',
                    'about','paper','method','using','used','into','than','there','these','the','and','for'}
            terms = sorted(t for t in tokens if len(t) > 2 and t not in stop and t not in matched)
            terms = terms or sorted(tokens)
            expression = ' OR '.join('"' + t.replace('"', '""') + '"' for t in terms)
            ranked = scratch.execute('SELECT chunk_id,bm25(evidence) FROM evidence '
                                     'WHERE evidence MATCH ? ORDER BY bm25(evidence) LIMIT ?',
                                     (expression, limit)).fetchall() if expression else []
            passages = [dict(chunks[cid], lexical_rank=i+1) for i, (cid, _) in enumerate(ranked)]
            return dict(status='named_paper_candidates', matches=matched, ambiguous_names=ambiguous,
                        passages=passages, support_verified=False)
        finally:
            scratch.close()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--database', type=Path, default=ROOT / 'data/candidates/papers_verified_gaps.db')
    parser.add_argument('--question')
    parser.add_argument('--samples', type=Path, default=ROOT / 'data/qa/challenge_samples.json')
    parser.add_argument('--out', type=Path, default=ROOT / 'results/named_paper_probe_20261011.json')
    args = parser.parse_args()
    probe = NamedPaperProbe(args.database)
    questions = ([dict(id='query', domain='user', question=args.question)] if args.question else
                 json.loads(args.samples.read_text(encoding='utf-8')))
    try:
        rows = [dict(id=q['id'], domain=q.get('domain'), question=q['question'],
                     **probe.query(q['question'])) for q in questions]
    finally:
        probe.db.close()
    report = dict(database=str(args.database), mode='diagnostic_only',
                  note='No reference answers indexed. Matching identity and lexical passages do not certify answer support.',
                  questions=len(rows), matched=sum(bool(r['passages']) for r in rows), rows=rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
