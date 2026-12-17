"""Download the open-access PDFs from RaulGhisa's corpus manifest that our library lacks (DONES + sample roles only).
Saves into data/eval_corpus/raul_extra/<role>/; keeps only files that start with %PDF and are under 60 MB; records
each outcome in data/eval_corpus/raul_extra/download_report.json. Nothing is added to any package here.

    python optimizer/fetch_raul_papers.py results/raul_missing_papers.json
"""
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/eval_corpus/raul_extra'
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) research-download'


def fetch(url, timeout=60, cap=60_000_000):
    req = urllib.request.Request(url, headers={'User-Agent': UA, 'Accept': 'application/pdf,*/*'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = r.read(cap + 1)
    if len(data) > cap:
        raise ValueError('too large')
    if not data.startswith(b'%PDF'):
        raise ValueError('not a PDF (%s)' % data[:20])
    return data


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rows = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    keep = [x for x in rows if set(x['roles']) & {'dones', 'sample', 'sample-candidate', 'manual'}]
    report = []
    for i, x in enumerate(keep, 1):
        role = 'dones' if 'dones' in x['roles'] else 'sample'
        name = re.sub(r'[^A-Za-z0-9]+', '_', x['title'])[:90] + '_' + x['sha1'][:8] + '.pdf'
        dst = OUT / role / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        status = 'exists' if dst.exists() else None
        if not status:
            try:
                dst.write_bytes(fetch(x['source_url']))
                status = 'ok'
            except Exception as e:
                status = f'fail: {e!r}'[:160]
        report.append(dict(title=x['title'], roles=x['roles'], qa_ids=x.get('qa_ids', []), url=x['source_url'],
                           doi=x.get('doi'), file=str(dst.relative_to(ROOT)) if status in ('ok', 'exists') else None,
                           status=status))
        print(f'{i}/{len(keep)} {status[:40]} {x["title"][:70]}', flush=True)
    (OUT / 'download_report.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    print('ok', sum(r['status'] in ('ok', 'exists') for r in report), 'of', len(report))


if __name__ == '__main__':
    main()
