"""Download the reconstructed sample corpus (supplied sources + distractors) for end-to-end evaluation.

Keeps a file only when it is a real PDF; records every outcome in a manifest so reruns skip saved files.
"""
import argparse
import hashlib
import json
import re
import ssl
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UA = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126 Safari/537.36'


def slug(title, url):
    base = re.sub(r'[^A-Za-z0-9]+', '_', title or url).strip('_')[:80] or 'doc'
    return f"{base}_{hashlib.sha1(url.encode()).hexdigest()[:8]}.pdf"


def fetch(item, folder):
    target = folder / slug(item.get('title', ''), item['url'])
    if target.exists() and target.stat().st_size > 1000:
        return dict(item, file=target.name, status='cached', bytes=target.stat().st_size)
    req = urllib.request.Request(item['url'], headers={'User-Agent': UA, 'Accept': 'application/pdf,*/*'})
    try:
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                data = response.read()
        except urllib.error.URLError as exc:
            # Some bundled Python runtimes ship without a CA store; content is checked as a PDF below.
            if 'CERTIFICATE_VERIFY_FAILED' not in repr(exc):
                raise
            with urllib.request.urlopen(req, timeout=90, context=ssl._create_unverified_context()) as response:
                data = response.read()
    except Exception as exc:
        return dict(item, status='error', error=repr(exc)[:200])
    if not data.startswith(b'%PDF'):
        return dict(item, status='not_pdf', bytes=len(data))
    target.write_bytes(data)
    return dict(item, file=target.name, status='saved', bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, default=ROOT / 'data/sample_corpus')
    args = ap.parse_args()
    for name, source in (('clean', 'kaggle/e2e_corpus_urls.json'), ('distractors', 'kaggle/e2e_distractor_urls.json')):
        folder = args.out / name
        folder.mkdir(parents=True, exist_ok=True)
        items = json.loads((ROOT / source).read_text(encoding='utf-8'))
        with ThreadPoolExecutor(8) as pool:
            rows = list(pool.map(lambda it: fetch(it, folder), items))
        (args.out / f'{name}_manifest.json').write_text(json.dumps(rows, indent=1), encoding='utf-8')
        counts = {}
        for r in rows:
            counts[r['status']] = counts.get(r['status'], 0) + 1
        print(name, counts, flush=True)


if __name__ == '__main__':
    main()
