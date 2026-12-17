"""Read-only breadth/content audit. Lexical coverage is not evidence sufficiency."""
import collections
import json
import re
import sqlite3
import statistics
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'results/knowledge_breadth_audit_20261011'
OUT.mkdir(exist_ok=True)
TARGETS = {
    'OneSearch': r'\bonesearch\b', 'ONB-MACF': r'\bonb[\s-]*macf\b',
    'WinStat': r'\bwinstat(?:flex)?\b', 'ThinkMore': r'\bthinkmore\b',
    'Fairness by Brute Force': r'fairness by brute force',
    'ZeroDiff': r'\bzerodiff\b', 'SimCLR': r'\bsimclr\b', 'Mamba': r'\bmamba\b',
    'GPAIS taxonomy': r'general purpose artificial intelligence systems|\bgpais\b',
    'REVEL': r'\brevel\b', 'Lush Banach spaces': r'\blush\b',
    'DONES lithium systems': r'(?:dones|ifmif)',
}
PATTERNS = {k: re.compile(v, re.I) for k, v in TARGETS.items()}
POINTS = {
    'DONES ICS bypass / 2.015': (re.compile(r'\b(?:ics|bypass|impurity)\b', re.I), re.compile(r'2[.,]015')),
    'Maintenance dose thresholds': (re.compile(r'(?:remote|hands.on|maintenance)', re.I), re.compile(r'(?:100\s*m\s*sv|10\s*[uμµ]\s*sv)', re.I)),
    'Beryllium half-life / 53.22': (re.compile(r'(?:beryllium|be.?7|7.?be|half.life)', re.I), re.compile(r'53[.,]22')),
}


def norm(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def connect(path):
    return sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)


def audit(path):
    db = connect(path)
    papers = {r[0]: {'source': r[1], 'title': r[2] or '', 'topic': r[3] or '',
                     'published': r[4], 'chunks': 0, 'characters': 0}
              for r in db.execute('SELECT id,source,title,topic,published FROM papers')}
    targets = {name: {'title_matches': [], 'mention_papers': set(), 'examples': []} for name in TARGETS}
    points = {name: {'papers': set(), 'examples': []} for name in POINTS}
    for pid, paper in papers.items():
        for name, pattern in PATTERNS.items():
            if pattern.search(paper['title']):
                targets[name]['title_matches'].append({'source': paper['source'], 'title': paper['title']})
    corrupt, total = 0, 0
    for pid, blob in db.execute('SELECT paper_id,text_z FROM chunks'):
        if blob is None:
            continue
        try:
            text = zlib.decompress(blob).decode('utf-8')
        except (zlib.error, UnicodeError):
            corrupt += 1
            continue
        total += 1
        paper = papers[pid]
        paper['chunks'] += 1
        paper['characters'] += len(text)
        flat = ' '.join(text.split())
        for name, pattern in PATTERNS.items():
            match = pattern.search(flat)
            if match:
                targets[name]['mention_papers'].add(pid)
                if len(targets[name]['examples']) < 3:
                    targets[name]['examples'].append({'source': paper['source'], 'title': paper['title'],
                        'excerpt': flat[max(0,match.start()-120):match.end()+220]})
        for name, (context, value) in POINTS.items():
            match = value.search(flat)
            if match and context.search(flat):
                points[name]['papers'].add(pid)
                if len(points[name]['examples']) < 5:
                    points[name]['examples'].append({'source': paper['source'], 'title': paper['title'],
                        'excerpt': flat[max(0,match.start()-180):match.end()+240]})
        if total % 50000 == 0:
            print(f'{path.name}: scanned {total} chunks', flush=True)
    for value in targets.values():
        value['mention_papers'] = len(value['mention_papers'])
    for value in points.values():
        value['papers'] = len(value['papers'])
    topics = collections.Counter(p['topic'] for p in papers.values())
    titles = collections.Counter(norm(p['title']) for p in papers.values())
    report = {'path': str(path), 'papers': len(papers), 'readable_chunks': total, 'unreadable_chunks': corrupt,
              'topic_counts': dict(topics.most_common()),
              'papers_without_text': sum(p['chunks'] == 0 for p in papers.values()),
              'papers_under_3000_chars': sum(p['characters'] < 3000 for p in papers.values()),
              'papers_under_10000_chars': sum(p['characters'] < 10000 for p in papers.values()),
              'median_characters_including_overlap': statistics.median(p['characters'] for p in papers.values()),
              'duplicate_normalized_title_groups': sum(n > 1 for k,n in titles.items() if k),
              'targets': targets, 'point_probes': points, 'paper_inventory': list(papers.values())}
    db.close()
    return report


reports = {}
for name, path in [('shipped', ROOT/'dist/submission_qasa_deadline_v53_source/papers.db'),
                   ('expanded', ROOT/'data/archives/papers_expanded_2961.db')]:
    reports[name] = audit(path)
    (OUT/f'{name}.json').write_text(json.dumps(reports[name], indent=2), encoding='utf-8')
    print(name, {k: reports[name][k] for k in ['papers','readable_chunks','papers_under_3000_chars']}, flush=True)

atlas = connect(ROOT/'data/paper_atlas/library.sqlite3')
atlas_papers = atlas.execute('SELECT title,abstract,year,url FROM papers').fetchall()
shipped_titles = {norm(p['title']) for p in reports['shipped']['paper_inventory']}
atlas_summary = {'papers': len(atlas_papers), 'with_abstract': sum(bool(r[1].strip()) for r in atlas_papers),
                 'exact_title_overlap_with_shipped': sum(norm(r[0]) in shipped_titles for r in atlas_papers),
                 'collections': atlas.execute('SELECT query FROM collections').fetchall()}
(OUT/'atlas.json').write_text(json.dumps(atlas_summary, indent=2), encoding='utf-8')
lines = ['# Knowledge-base breadth audit — 11 October 2026', '',
    'This is an inventory and lexical diagnostic, not proof that a question is answerable. '
    'Topic labels are ingestion categories, not independently verified subject classifications. '
    'Character counts include overlapping text; short records suggest limited content but do not prove abstract-only ingestion.', '',
    '## Content inventory', '', '| Collection | Papers | Readable chunks | Records under 3,000 characters | Records under 10,000 characters |',
    '|---|---:|---:|---:|---:|']
for name,r in reports.items():
    lines.append(f"| {name} | {r['papers']} | {r['readable_chunks']} | {r['papers_under_3000_chars']} | {r['papers_under_10000_chars']} |")
lines += ['', '## Public-sample named subjects', '',
          'Title matches are candidates, not verified exact target papers. Body mentions may occur only in references. Counts do not establish supporting evidence.', '',
          '| Subject | Shipped title matches | Shipped papers mentioning it | Expanded title matches | Expanded papers mentioning it |', '|---|---:|---:|---:|---:|']
for name in TARGETS:
    a,b = (r['targets'][name] for r in reports.values())
    lines.append(f"| {name} | {len(a['title_matches'])} | {a['mention_papers']} | {len(b['title_matches'])} | {b['mention_papers']} |")
lines += ['', '## Targeted numerical probes', '',
          'These probes require a number and a related term in the same chunk. A match is a lead for manual verification; a miss may reflect alternate notation, figures, or extraction loss.', '']
for name in POINTS:
    lines.append(f"- {name}: shipped {reports['shipped']['point_probes'][name]['papers']} papers; expanded {reports['expanded']['point_probes'][name]['papers']} papers.")
lines += ['', '## Topic distribution', '', '| Ingestion category | Shipped | Expanded |', '|---|---:|---:|']
for topic in sorted(set(reports['shipped']['topic_counts']) | set(reports['expanded']['topic_counts'])):
    lines.append(f"| {topic} | {reports['shipped']['topic_counts'].get(topic,0)} | {reports['expanded']['topic_counts'].get(topic,0)} |")
lines += ['', '## Atlas connection', '',
          f"Atlas holds {atlas_summary['papers']} records; {atlas_summary['exact_title_overlap_with_shipped']} have an exact normalized-title match in the shipped knowledge base. Atlas records and the competition database are distinct collections; adding to Atlas does not automatically update the submission.", '',
          'The recommended package sets ARXIV_K=0: bundled passages are not injected into the answer context. The database can still contribute acronym expansion. Therefore better bundled coverage alone will not fix missing answer evidence without evaluating when to retrieve it.', '',
          '## Scope limitation', '',
          'This audits our bundled and archived databases, not the hidden evaluator corpus. It cannot certify overall competition coverage. The next step is to verify exact target sources and supporting passages, then compare evidence present in storage versus evidence actually retrieved. Keep benchmark references out of the production evidence database.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(OUT/'REPORT.md', flush=True)
