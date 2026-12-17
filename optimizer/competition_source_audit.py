"""Record user-specified publication sources and inspect stored provenance only."""
import csv
import json
import sqlite3
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
DOMAINS = '''accelconf.web.cern.ch
aclanthology.org
arxiv.org
digital-library.theiet.org
dl.acm.org
ems.press
escholarship.org
ieeexplore.ieee.org
indico.jacow.org
iopscience.iop.org
journals.sagepub.com
link.springer.com
ojs.aaai.org
onlinelibrary.wiley.com
openreview.net
papers.ssrn.com
pmc.ncbi.nlm.nih.gov
proceedings.jacow.org
proceedings.neurips.cc
scipub.euro-fusion.org
www.biorxiv.org
www.frontiersin.org
www.hindawi.com
www.ijcai.org
www.impan.pl
www.jacow.org
www.jmlr.org
www.mdpi.com
www.nature.com
www.sciencedirect.com
www.tandfonline.com
www.thelancet.com'''.splitlines()
out = ROOT / 'results/competition_source_audit_20261011'
out.mkdir(parents=True, exist_ok=True)
registry = ROOT / 'data/paper_atlas/competition_sources.json'
registry.write_text(json.dumps({'scope': 'All papers in the competition source list, as requested by user',
    'completeness_status': 'unverifiable_until_individual_paper_inventory_is_supplied',
    'source_urls': ['https://' + d for d in DOMAINS], 'required_papers': None,
    'note': 'A domain registry is not a complete paper list, downloader capability, or certification of full-text availability.'}, indent=2), encoding='utf-8')


def host(url):
    value = (urlparse(url or '').hostname or '').lower()
    return value.removeprefix('www.')


def match(url, domain):
    value, target = host(url), domain.removeprefix('www.')
    return value == target or value.endswith('.' + target)


counts = {d: {'source': 'https://' + d} for d in DOMAINS}
unknown = {}
for label, path in [('shipped', ROOT/'dist/submission_qasa_deadline_v53_source/papers.db'),
                    ('expanded', ROOT/'data/archives/papers_expanded_2961.db'),
                    ('atlas', ROOT/'data/paper_atlas/library.sqlite3')]:
    db = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    rows = db.execute('SELECT title,url,open_access_url FROM papers' if label == 'atlas'
                      else 'SELECT title,source,url FROM papers').fetchall()
    unmatched = 0
    for d in DOMAINS:
        hits = [r for r in rows if any(match(u, d) for u in r[1:])]
        counts[d][label + '_stored_url_matches'] = len(hits)
    for r in rows:
        if not any(match(u, d) for u in r[1:] for d in DOMAINS):
            unmatched += 1
    unknown[label] = {'total_records': len(rows), 'records_without_matching_stored_publisher_url': unmatched}
    db.close()
with (out/'coverage.csv').open('w', newline='', encoding='utf-8') as f:
    writer = csv.DictWriter(f, fieldnames=list(next(iter(counts.values()))))
    writer.writeheader()
    writer.writerows(counts.values())
(out/'unresolved_provenance.json').write_text(json.dumps(unknown, indent=2), encoding='utf-8')
lines = ['# Competition source coverage registry', '',
    'All 32 user-specified sources are recorded. Individual required papers have not been supplied; 100% completeness is not yet measurable.', '',
    'These counts match stored source/URL metadata, not downloads verified from each publisher. Records stored under OpenAlex or another intermediary may belong to a listed publisher even when its count is zero. Publisher aliases are not exhaustively resolved. Do not interpret zero as a proven absence of its papers.', '',
    '| Source | Shipped URL matches | Expanded URL matches | Atlas URL matches |', '|---|---:|---:|---:|']
for row in counts.values():
    lines.append('| ' + ' | '.join(str(v) for v in row.values()) + ' |')
lines += ['', '## Required completeness ledger', '',
    'For every entry in an authoritative paper list, record DOI/arXiv ID/title; original and resolved source URL; metadata status; full-text status; extraction status; table/equation/figure limitations; index status; and a source-passage retrieval check. Mark inaccessible or missing entries explicitly. Abstract-only records must not count as full-text completion. Do not put benchmark reference answers into the evidence collection.', '',
    'The registry does not change the active Atlas UI or start scraping entire publication sites.']
(out/'REPORT.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
print(json.dumps({'registered_sources': len(DOMAINS), 'provenance': unknown, 'report': str(out/'REPORT.md')}, indent=2))
