"""Download open primary sources for measured corpus-breadth gaps.

Each PDF is kept only when the first pages contain the expected title phrase.
Nothing is inserted into the scored V57 database.
"""
import hashlib
import json
import urllib.request
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data/candidates/breadth_gaps"
MANIFEST = ROOT / "results/corpus_breadth_20261012/gap_sources.json"
UA = "Mozilla/5.0 (compatible; corpus-breadth/1.0; open-access PDF)"

ITEMS = [
    dict(
        key="cern_sample_efficient_rl",
        title="Sample-efficient reinforcement learning for CERN accelerator control",
        topic="ai-particle-accelerators",
        must_contain="sample-efficient reinforcement learning",
        urls=[
            "https://journals.aps.org/prab/pdf/10.1103/PhysRevAccelBeams.23.124801",
            "https://www.um.edu.mt/library/oar/bitstream/123456789/70594/1/PhysRevAccelBeams.23.124801.pdf",
        ],
    ),
    dict(
        key="jlab_srf_faults",
        title="Superconducting radio-frequency cavity fault classification using machine learning at Jefferson Laboratory",
        topic="ai-particle-accelerators",
        must_contain="cavity fault",
        urls=["https://arxiv.org/pdf/2006.06562"],
    ),
    dict(
        key="digital_twin_architecture",
        title="Closing the Loop: Deploying Auto-Generating Digital Twins for Particle Accelerators",
        topic="ai-particle-accelerators",
        must_contain="digital twin",
        urls=["https://arxiv.org/pdf/2604.19101"],
    ),
    dict(
        key="digital_twin_calibration",
        title="Machine learning assisted Bayesian calibration of an accelerator digital twin from orbit response data",
        topic="ai-particle-accelerators",
        must_contain="digital twin",
        urls=["https://arxiv.org/pdf/2608.17820"],
    ),
    dict(
        key="fermilab_rf_drift",
        title="Time-drift aware RF optimization with machine learning techniques",
        topic="ai-particle-accelerators",
        must_contain="rf",
        urls=["https://arxiv.org/pdf/2307.04544"],
    ),
    dict(
        key="llrf_resonance_control",
        title="Machine Learning-Based LLRF and Resonance Control of Superconducting Cavities",
        topic="ai-particle-accelerators",
        must_contain="llrf",
        urls=["https://proceedings.jacow.org/ipac2021/papers/mopab290.pdf"],
    ),
    dict(
        key="rfq_neural_surrogate",
        title="Neural Networks as Effective Surrogate Models of Radio-Frequency Quadrupole Particle Accelerator Simulations",
        topic="ai-particle-accelerators",
        must_contain="surrogate",
        urls=["https://arxiv.org/pdf/2210.11451"],
    ),
]


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()
        final = response.geturl()
    if not data.startswith(b"%PDF"):
        raise RuntimeError(f"not a PDF ({len(data)} bytes) from {final}")
    return data, final


def first_pages(data, pages=2):
    with pymupdf.open(stream=data, filetype="pdf") as document:
        count = document.page_count
        text = "\n".join(page.get_text() for page in document[:pages])
    return count, text


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in ITEMS:
        row = dict(item)
        row.pop("urls")
        path = DEST / f"{item['key']}.pdf"
        error = None
        data = None
        used = None
        for url in item["urls"]:
            try:
                data, used = fetch(url)
                error = None
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
        if data is None:
            row.update(status="download_failed", error=error, urls=item["urls"])
            rows.append(row)
            print(item["key"], "FAILED", error, flush=True)
            continue
        pages, preview = first_pages(data)
        flat = " ".join(preview.split()).casefold()
        if item["must_contain"].casefold() not in flat:
            row.update(status="rejected_identity", url=used, pages=pages,
                       preview=flat[:400], error="expected title phrase absent from first pages")
            rows.append(row)
            print(item["key"], "REJECTED identity", flush=True)
            continue
        path.write_bytes(data)
        row.update(
            status="downloaded",
            url=used,
            path=str(path.relative_to(ROOT)).replace("\\", "/"),
            pages=pages,
            sha256=hashlib.sha256(data).hexdigest(),
            bytes=len(data),
        )
        rows.append(row)
        print(item["key"], pages, "pages", row["sha256"][:12], flush=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print("manifest", MANIFEST, flush=True)


if __name__ == "__main__":
    main()
