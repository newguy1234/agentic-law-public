"""Find open-access papers in the competition's topic space that the bundled library lacks, and download them.

Enumerates OpenAlex works for DONES/accelerator and Granada-group AI topics, drops works whose normalized title
is already in the library, and keeps a PDF only if it is a real PDF whose first page contains most of the title
words. Every decision is written to data/candidates/v60_breadth/manifest.json.
"""
import argparse
import json
import re
import sqlite3
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/candidates/v60_breadth'
API = 'https://api.openalex.org/works'
MAILTO = 'agentic-law@example.org'
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126 Safari/537.36'}
# (topic label, OpenAlex filter). Searches are title/abstract; author filters cover the organisers' group.
QUERIES = [
    ('dones', 'title_and_abstract.search:IFMIF-DONES'),
    ('dones', 'title_and_abstract.search:IFMIF'),
    ('dones', 'title_and_abstract.search:LIPAc'),
    ('dones', 'title_and_abstract.search:"fusion neutron source" lithium'),
    ('dones', 'title_and_abstract.search:"lithium target" neutron irradiation'),
    ('dones', 'title_and_abstract.search:"DEMO oriented neutron source"'),
    ('dones', 'title_and_abstract.search:"remote handling" fusion facility'),
    ('dones', 'title_and_abstract.search:"beam dump" deuteron accelerator'),
    ('dones', 'title_and_abstract.search:"radiofrequency quadrupole" deuteron'),
    ('dones', 'title_and_abstract.search:"liquid lithium" loop'),
    ('accel', 'title_and_abstract.search:"beam diagnostics" "proton accelerator"'),
    ('accel', 'title_and_abstract.search:"beam loss monitor" accelerator'),
    ('ai-fcm', 'title_and_abstract.search:"fuzzy cognitive map"'),
    ('ai-fl', 'title_and_abstract.search:"federated learning" byzantine'),
    ('ai-xai', 'title_and_abstract.search:"explainable artificial intelligence" evaluation metric'),
    ('ai-gpai', 'title_and_abstract.search:"general purpose artificial intelligence"'),
    ('ai-ts', 'title_and_abstract.search:"time series" window statistics transformer'),
    ('ai-fair', 'title_and_abstract.search:fairness "output modification"'),
    ('ai-granada', 'authorships.institutions.ror:https://ror.org/04njjy449,concepts.id:C154945302'),
    # Public samples also ask about landmark papers (SimCLR, Mamba): cover the most-cited AI/ML literature.
    ('ai-classic', 'concepts.id:C108583219,locations.source.id:S4306400194|cited_by_count:desc'),
    ('ai-classic', 'concepts.id:C154945302,locations.source.id:S4306400194|cited_by_count:desc'),
]


def norm(title):
    return re.sub(r'[^a-z0-9]', '', (title or '').lower())[:90]


def words(text):
    return {w for w in re.findall(r'[a-z]{4,}', (text or '').lower())}


def library_titles(db):
    with sqlite3.connect(db) as conn:
        return {norm(t) for (t,) in conn.execute('SELECT title FROM papers') if t}


def search(label, flt, years, per_query):
    rows, cursor = [], '*'
    flt, _, sort = flt.partition('|')
    while cursor and len(rows) < per_query:
        params = dict(filter=f'{flt},is_oa:true,from_publication_date:{years}-01-01', per_page=100,
                      cursor=cursor, mailto=MAILTO, select='id,title,doi,publication_year,best_oa_location,'
                      'locations,primary_location,type')
        if sort:
            params['sort'] = sort
        try:
            data = requests.get(API, params=params, timeout=60).json()
        except Exception as exc:
            print('search failed', label, flt, exc, flush=True)
            break
        for work in data.get('results', []):
            urls = []
            for loc in [work.get('best_oa_location')] + (work.get('locations') or []):
                if loc and loc.get('pdf_url') and loc['pdf_url'] not in urls:
                    urls.append(loc['pdf_url'])
            if work.get('title') and urls:
                rows.append(dict(openalex=work['id'], title=work['title'], year=work.get('publication_year'),
                                 doi=work.get('doi'), urls=urls[:3], topic=label))
        cursor = data.get('meta', {}).get('next_cursor')
        time.sleep(.2)
    return rows[:per_query]


def fetch_bytes(url):
    """Plain HTTP first; curl second, because several publishers block Python clients but not curl."""
    try:
        data = requests.get(url, headers=UA, timeout=60).content
        if data.startswith(b'%PDF'):
            return data
    except Exception:
        pass
    try:
        result = subprocess.run(['curl.exe', '-sL', '--max-time', '90', '-A', UA['User-Agent'],
                                 '-H', 'Accept: application/pdf,*/*;q=0.8', url], capture_output=True, timeout=120)
        return result.stdout
    except Exception:
        return b''


def alternative_urls(row):
    """Repository copies listed by Semantic Scholar, and an arXiv title match."""
    urls = []
    if row.get('doi'):
        doi = row['doi'].replace('https://doi.org/', '')
        try:
            data = requests.get(f'https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}',
                                params=dict(fields='openAccessPdf,externalIds'), timeout=30).json()
            if (data.get('openAccessPdf') or {}).get('url'):
                urls.append(data['openAccessPdf']['url'])
            if (data.get('externalIds') or {}).get('ArXiv'):
                urls.append('https://arxiv.org/pdf/' + data['externalIds']['ArXiv'])
        except Exception:
            pass
    return [u for u in urls if u not in row['urls']]


def download(row):
    import fitz
    target = OUT / 'pdfs' / (row['openalex'].rsplit('/', 1)[-1] + '.pdf')
    if target.exists():
        return dict(row, file=target.name, status='cached')
    queue, extended = list(row['urls']), False
    while queue or not extended:
        if not queue:
            extended = True
            queue = alternative_urls(row)
            row['urls'] = row['urls'] + queue
            continue
        url = queue.pop(0)
        data = fetch_bytes(url)
        if not data.startswith(b'%PDF') or len(data) < 20_000:
            row.setdefault('errors', []).append(f'not pdf from {url[:80]}')
            continue
        try:
            with fitz.open(stream=data, filetype='pdf') as doc:
                first = ' '.join(doc[i].get_text() for i in range(min(2, len(doc))))
                pages = len(doc)
        except Exception as exc:
            row.setdefault('errors', []).append('unreadable ' + repr(exc)[:80])
            continue
        title_words = words(row['title'])
        overlap = len(title_words & words(first)) / max(1, len(title_words))
        if overlap < .6:
            row.setdefault('errors', []).append(f'title mismatch {overlap:.2f}')
            continue
        target.write_bytes(data)
        return dict(row, file=target.name, status='saved', url=url, pages=pages, title_overlap=round(overlap, 2))
    return dict(row, status='failed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--db', type=Path, default=ROOT / 'submission_v60/papers.db')
    ap.add_argument('--years', type=int, default=2015)
    ap.add_argument('--per-query', type=int, default=300)
    ap.add_argument('--max-new', type=int, default=600)
    args = ap.parse_args()
    (OUT / 'pdfs').mkdir(parents=True, exist_ok=True)
    have = library_titles(args.db)
    found = {}
    for label, flt in QUERIES:
        rows = search(label, flt, args.years, args.per_query)
        fresh = [r for r in rows if norm(r['title']) not in have]
        for r in fresh:
            found.setdefault(norm(r['title']), r)
        print(f'{label:10s} {len(rows):4d} OA works, {len(rows) - len(fresh):4d} already in library, '
              f'{len(fresh):4d} missing | {flt}', flush=True)
    candidates = list(found.values())[:args.max_new]
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(download, candidates))
    manifest = dict(library=str(args.db), library_papers=len(have), candidates=len(candidates),
                    saved=sum(r['status'] in ('saved', 'cached') for r in results), rows=results)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding='utf-8')
    by_topic = {}
    for r in results:
        key = (r['topic'], r['status'] in ('saved', 'cached'))
        by_topic[key] = by_topic.get(key, 0) + 1
    print(json.dumps({f'{t}:{"ok" if ok else "fail"}': n for (t, ok), n in sorted(by_topic.items())}, indent=1))


if __name__ == '__main__':
    main()
