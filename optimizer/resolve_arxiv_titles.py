"""Resolve paper titles to open-access PDF locations via OpenAlex; prints JSON lines.

    python optimizer/resolve_arxiv_titles.py titles.txt     # one "title|author" per line
"""
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request


def _norm(text):
    return ' '.join(re.sub(r'[^a-z0-9 ]+', ' ', (text or '').lower()).split())


def resolve(title, author=''):
    params = dict(search=title, per_page=8, mailto='research@example.org',
                  select='id,doi,title,publication_year,authorships,open_access,best_oa_location,locations')
    url = 'https://api.openalex.org/works?' + urllib.parse.urlencode(params)
    with urllib.request.urlopen(url, timeout=30) as response:
        works = json.load(response)['results']
    best = None
    for work in works:
        score = difflib.SequenceMatcher(None, _norm(title), _norm(work['title'])).ratio()
        names = ' '.join(a['author']['display_name'] for a in work['authorships']).lower()
        if author and author.lower() in names:
            score += 0.2
        if not best or score > best[0]:
            best = (score, work)
    if not best:
        return dict(title=title, found=None)
    score, work = best
    pdfs = [loc.get('pdf_url') for loc in work.get('locations') or [] if loc.get('pdf_url')]
    return dict(title=title, score=round(score, 3), found=work['title'], year=work['publication_year'],
                doi=work['doi'], oa=work['open_access']['oa_status'],
                oa_url=work['open_access'].get('oa_url'), pdfs=pdfs[:4])


def main():
    for line in open(sys.argv[1], encoding='utf-8'):
        if line.strip():
            title, _, author = line.strip().partition('|')
            print(json.dumps(resolve(title, author), ensure_ascii=False), flush=True)
            time.sleep(0.3)


if __name__ == '__main__':
    main()
