"""Download open-access source papers listed in a manifest and index them into the candidate DB.

    python optimizer/acquire_benchmark_sources.py data/benchmarks/accel_ir/source_manifest.json

Manifest entries: {"title", "url" (canonical key), "pdfs": [mirror, ...]}. Only the PDF is stored,
never benchmark answers.
"""
import json
import re
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PDF_DIR = ROOT / 'data/manual_pdfs/benchmark_sources'
HEADERS = {'User-Agent': 'Mozilla/5.0 (research corpus builder; open-access only)'}


def fetch_pdf(urls, target):
    for url in urls:
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=HEADERS), timeout=60) as response:
                body = response.read()
        except Exception as error:
            print('  miss', url, type(error).__name__, str(error)[:80])
            continue
        if body[:5] == b'%PDF-':
            target.write_bytes(body)
            return url
        print('  not a pdf', url, body[:60])
    return None


def main():
    manifest = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
    database = sys.argv[2] if len(sys.argv) > 2 else str(ROOT / 'data/candidates/papers_verified_gaps.db')
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    report = []
    for entry in manifest:
        slug = re.sub(r'[^A-Za-z0-9]+', '_', entry['title'])[:80].strip('_')
        target = PDF_DIR / (slug + '.pdf')
        source = 'cached' if target.exists() else fetch_pdf(entry['pdfs'], target)
        if not source:
            report.append(dict(title=entry['title'], status='no-oa-pdf'))
            continue
        done = subprocess.run([sys.executable, str(ROOT / 'optimizer/index_manual_pdfs.py'), str(target),
                               '--title', entry['title'], '--url', entry['url'], '--database', database],
                              capture_output=True, text=True, encoding='utf-8')
        line = (done.stdout.strip().splitlines() or [''])[-1]
        report.append(dict(title=entry['title'], status='ok' if done.returncode == 0 else 'index-failed',
                           pdf=source, result=line or done.stderr[-300:]))
        print(json.dumps(report[-1], ensure_ascii=False), flush=True)
    print(json.dumps(dict(indexed=sum(r['status'] == 'ok' for r in report),
                          missing=[r['title'] for r in report if r['status'] != 'ok'])))


if __name__ == '__main__':
    main()
