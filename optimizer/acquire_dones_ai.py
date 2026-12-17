"""Download open primary sources that apply machine learning to IFMIF-DONES."""
import hashlib
import json
import urllib.request
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data/candidates/dones_ai"
MANIFEST = ROOT / "results/corpus_breadth_20261012/dones_ai_sources.json"
UA = "Mozilla/5.0 (compatible; corpus-breadth/1.0; open-access PDF)"

ITEMS = [
    dict(
        key="dones_neural_operators",
        title="Differentiable Deep Learning Surrogate Models Applied to the Optimization of the IFMIF-DONES Facility",
        topic="ai-dones",
        must_contain="ifmif-dones",
        urls=["https://www.mdpi.com/2571-712X/8/1/21/pdf"],
    ),
    dict(
        key="dones_fno_control",
        title="Applications of Fourier Neural Operators in the IFMIF-DONES Accelerator",
        topic="ai-dones",
        must_contain="fourier neural",
        urls=["https://openreview.net/pdf?id=FL6ePnpBhB"],
    ),
    dict(
        key="dones_diagnostics_ai",
        title="The IFMIF-DONES Diagnostics and Control Systems: Current Design Status, Integration Issues and Future Perspectives Embedding Artificial Intelligence Tools",
        topic="ai-dones",
        must_contain="artificial intelligence",
        urls=[
            "https://iris.enea.it/retrieve/34d83043-d315-41fc-b1de-9e6d2ded810f/The%20IFMIF-DONES%20Diagnostics%20and%20Control%20Systems_%20Current%20Design%20Status%2C%20Integration%20Issues%20and%20Future%20Perspectives%20Embedding%20Artificial%20Intelligence%20Tools.pdf"
        ],
    ),
]


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/pdf"})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
        final = response.geturl()
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"not a PDF ({len(data)} bytes) from {final}")
    return data, final


def first_pages(data, pages=2):
    with pymupdf.open(stream=data, filetype="pdf") as document:
        text = "\n".join(page.get_text() for page in document[:pages])
        return document.page_count, text


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in ITEMS:
        row = {k: item[k] for k in ("key", "title", "topic", "must_contain")}
        path = DEST / f"{item['key']}.pdf"
        data = used = error = None
        for url in item["urls"]:
            try:
                data, used = fetch(url)
                error = None
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        if data is None:
            row.update(status="download_failed", error=error)
            rows.append(row)
            print(item["key"], "FAILED", error, flush=True)
            continue
        pages, preview = first_pages(data)
        flat = " ".join(preview.split()).casefold()
        if item["must_contain"].casefold() not in flat:
            row.update(status="rejected_identity", url=used, pages=pages, preview=flat[:400])
            rows.append(row)
            print(item["key"], "REJECTED", flush=True)
            continue
        path.write_bytes(data)
        row.update(status="downloaded", url=used, path=str(path.relative_to(ROOT)).replace("\\", "/"),
                   pages=pages, sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        rows.append(row)
        print(item["key"], pages, "pages", row["sha256"][:12], flush=True)
    MANIFEST.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("manifest", MANIFEST, flush=True)


if __name__ == "__main__":
    main()
